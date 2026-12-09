"""Prépare les PAIRES DIFFICILES à étiqueter à la main : data/pairs_hard.csv

Usage (racine du projet, venv actif) :
    python scripts/build_hard_pairs.py
    -> ouvre data/pairs_hard.csv (Excel ou VS Code), regarde chaque image dans data/test_images/,
       et remplis la colonne  human_label  avec UNE lettre :
           c = cohérent   (un lecteur trouverait l'image plausible pour ce titre)
           i = incohérent (l'image n'a clairement rien à voir avec le titre)
           ? = ambigu     (tu hésites : la paire sera ignorée)
    Juge avec tes yeux, SANS regarder ce que le système prédit. Ne change pas les lignes.

Deux sortes de paires, toutes DIFFICILES pour la table de compatibilité :
 - voisines  : catégories compatibles selon la table (finance/politique, finance/tech, médical/tech,
               religion/culture) mais dont le sujet peut très bien ne pas correspondre ;
 - meme_cat  : même catégorie, sujet différent (ex. titre sur un club de foot, image d'un stade vide).
La table dit « compatible » pour toutes : seul le score CLIP peut les départager. C'est donc
exactement ce qui permet de juger la règle lo.
Le fichier est séparé par des points-virgules pour s'ouvrir correctement dans Excel en français.
"""
import argparse
import csv
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "server"))

from image.compat import NEIGHBOUR_PAIRS  # noqa: E402

SEED = 7

# traduction française des titres de data/titles_seed.csv (pour étiqueter sans lire l'arabe)
FR = {
    "منتخب الجزائر يفوز في مباراة ودية أمام تونس": "L'Algérie bat la Tunisie en match amical",
    "ريال مدريد يتأهل إلى نهائي دوري أبطال أوروبا": "Le Real Madrid se qualifie pour la finale de la Ligue des champions",
    "اللاعب المصري محمد صلاح يسجل هدفين في الدوري الإنجليزي": "Mohamed Salah marque deux buts en Premier League",
    "الترجي التونسي يتوج بلقب البطولة للمرة الثلاثين": "L'Espérance de Tunis sacrée championne pour la 30e fois",
    "المنتخب المغربي يستعد لمواجهة حاسمة في تصفيات كأس العالم": "Le Maroc prépare un match décisif des qualifications du Mondial",
    "انطلاق بطولة العالم لألعاب القوى بمشاركة عربية واسعة": "Début des Mondiaux d'athlétisme avec une large participation arabe",
    "فوز تاريخي لمنتخب السعودية على الأرجنتين": "Victoire historique de l'Arabie saoudite sur l'Argentine",
    "نادي الأهلي يعلن التعاقد مع مدرب جديد": "Al Ahly annonce un nouvel entraîneur",
    "ارتفاع أسعار النفط وتراجع أسواق الأسهم الخليجية": "Hausse du pétrole et recul des bourses du Golfe",
    "البنك المركزي يرفع أسعار الفائدة لمواجهة التضخم": "La banque centrale relève ses taux contre l'inflation",
    "الاقتصاد المصري يسجل نموا بنسبة خمسة بالمئة": "L'économie égyptienne croît de 5 %",
    "بورصة الرياض تغلق على ارتفاع بدعم من أسهم البنوك": "La Bourse de Riyad clôture en hausse, portée par les banques",
    "انخفاض قيمة الدينار أمام الدولار في السوق الموازية": "Le dinar chute face au dollar au marché parallèle",
    "صندوق النقد الدولي يتوقع تحسن النمو في المنطقة العربية": "Le FMI prévoit une amélioration de la croissance dans la région arabe",
    "شركة أرامكو تعلن أرباحا قياسية في الربع الثالث": "Aramco annonce des bénéfices records au 3e trimestre",
    "الحكومة تطلق خطة لخفض العجز في الميزانية": "Le gouvernement lance un plan de réduction du déficit budgétaire",
    "وزارة الصحة تطلق حملة وطنية للتلقيح ضد الإنفلونزا": "Le ministère de la Santé lance une campagne nationale de vaccination contre la grippe",
    "دراسة جديدة تكشف علاقة النوم بأمراض القلب": "Une étude révèle le lien entre sommeil et maladies cardiaques",
    "اكتشاف علاج واعد لمرض السكري من النوع الثاني": "Un traitement prometteur découvert pour le diabète de type 2",
    "منظمة الصحة العالمية تحذر من انتشار فيروس جديد": "L'OMS met en garde contre la propagation d'un nouveau virus",
    "افتتاح مستشفى متخصص في علاج السرطان": "Ouverture d'un hôpital spécialisé dans le traitement du cancer",
    "أطباء ينصحون بالفحص المبكر للكشف عن سرطان الثدي": "Des médecins recommandent le dépistage précoce du cancer du sein",
    "ارتفاع حالات الإصابة بالحساسية الموسمية": "Hausse des cas d'allergies saisonnières",
    "نجاح عملية جراحية دقيقة لزراعة الكلى": "Greffe de rein délicate réussie",
    "الرئيس يستقبل وفدا برلمانيا في القصر الرئاسي": "Le président reçoit une délégation parlementaire au palais",
    "قمة عربية طارئة لبحث التطورات الإقليمية": "Sommet arabe d'urgence sur les développements régionaux",
    "البرلمان يصوت على مشروع قانون الانتخابات الجديد": "Le Parlement vote le nouveau projet de loi électorale",
    "وزراء الخارجية يجتمعون لمناقشة الأزمة السياسية": "Les ministres des Affaires étrangères discutent de la crise politique",
    "الأمم المتحدة تدعو إلى وقف إطلاق النار": "L'ONU appelle à un cessez-le-feu",
    "الحكومة تعلن تشكيلة وزارية جديدة": "Le gouvernement annonce un nouveau cabinet",
    "زعماء الدول يوقعون اتفاقية تعاون مشتركة": "Des chefs d'État signent un accord de coopération",
    "تظاهرات في العاصمة للمطالبة بإصلاحات سياسية": "Manifestations dans la capitale pour des réformes politiques",
    "ملايين المصلين يؤدون صلاة الجمعة في المسجد الحرام": "Des millions de fidèles à la prière du vendredi à la Mosquée sacrée",
    "انطلاق موسم الحج وسط إجراءات تنظيمية مشددة": "Début du pèlerinage sous un dispositif d'organisation renforcé",
    "دار الإفتاء تعلن موعد أول أيام شهر رمضان": "Dar al-Ifta annonce le premier jour du Ramadan",
    "افتتاح مسجد جديد يتسع لآلاف المصلين": "Ouverture d'une nouvelle mosquée de plusieurs milliers de places",
    "علماء يناقشون أحكام الزكاة في ندوة دينية": "Des savants débattent des règles de la zakat lors d'un colloque",
    "المسلمون يحتفلون بعيد الأضحى المبارك": "Les musulmans fêtent l'Aïd al-Adha",
    "تلاوة القرآن الكريم في مسابقة دولية": "Récitation du Coran lors d'un concours international",
    "ليلة القدر في العشر الأواخر من رمضان": "La nuit du Destin, dans les dix derniers jours du Ramadan",
    "افتتاح معرض الفن التشكيلي في المتحف الوطني": "Ouverture d'une exposition d'arts plastiques au musée national",
    "مهرجان السينما العربية يكرم نجوما من المنطقة": "Le festival du cinéma arabe honore des stars de la région",
    "صدور رواية جديدة للكاتب الجزائري": "Parution d'un nouveau roman de l'écrivain algérien",
    "حفل موسيقي كبير في دار الأوبرا": "Grand concert à l'Opéra",
    "ترميم قلعة أثرية تعود إلى العصر العثماني": "Restauration d'une forteresse de l'époque ottomane",
    "معرض الكتاب الدولي يستقطب آلاف الزوار": "Le Salon international du livre attire des milliers de visiteurs",
    "فرقة مسرحية تقدم عرضا جديدا في مهرجان قرطاج": "Une troupe présente un nouveau spectacle au festival de Carthage",
    "اليونسكو تدرج موقعا أثريا في قائمة التراث العالمي": "L'UNESCO inscrit un site archéologique au patrimoine mondial",
    "شركة تطلق هاتفا ذكيا جديدا بمعالج متطور": "Une entreprise lance un smartphone avec un processeur avancé",
    "الذكاء الاصطناعي يغير مستقبل الوظائف": "L'intelligence artificielle change l'avenir des métiers",
    "إطلاق شبكة الجيل الخامس في عدة مدن عربية": "Lancement de la 5G dans plusieurs villes arabes",
    "باحثون يطورون روبوتا قادرا على إجراء العمليات": "Des chercheurs développent un robot capable d'opérer",
    "ثغرة أمنية خطيرة في نظام التشغيل الشهير": "Faille de sécurité grave dans un système d'exploitation célèbre",
    "تطبيق جديد لتعلم اللغات يحقق ملايين التحميلات": "Une nouvelle appli d'apprentissage des langues dépasse des millions de téléchargements",
    "شركة ناشئة تبتكر بطارية تشحن في دقائق": "Une start-up invente une batterie qui se charge en quelques minutes",
    "مؤتمر التقنية يستعرض أحدث الابتكارات الرقمية": "Un salon tech présente les dernières innovations numériques",
}


def read_csv(path):
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--titles", default=str(ROOT / "data" / "titles_seed.csv"))
    ap.add_argument("--n-neighbour", type=int, default=3, help="paires par sens et par couple voisin")
    ap.add_argument("--n-same", type=int, default=3, help="paires même catégorie par catégorie")
    args = ap.parse_args()
    out = ROOT / "data" / "pairs_hard.csv"
    if out.exists():
        print(f"{out} existe déjà (peut-être déjà étiqueté). Renomme-le si tu veux le refaire.")
        return
    rnd = random.Random(SEED)

    imgs = [r for r in read_csv(ROOT / "data" / "test_images" / "sources.csv") if r["gold_category"] != "generic"]
    titles = read_csv(args.titles)
    imgs_by, titles_by = {}, {}
    for r in imgs:
        imgs_by.setdefault(r["gold_category"], []).append(r["file"])
    for r in titles:
        titles_by.setdefault(r["category"], []).append(r["title"])

    rows, used = [], set()

    def add(img_cat, title_cat, kind, n):
        for _ in range(n):
            for _try in range(50):
                f, t = rnd.choice(imgs_by[img_cat]), rnd.choice(titles_by[title_cat])
                if (f, t) not in used:
                    used.add((f, t))
                    rows.append([f, img_cat, t, title_cat, kind])
                    break

    for a, b in NEIGHBOUR_PAIRS:
        add(a, b, "voisines", args.n_neighbour)   # image a, titre b
        add(b, a, "voisines", args.n_neighbour)   # image b, titre a
    for cat in sorted(imgs_by):
        add(cat, cat, "meme_cat", args.n_same)
    rnd.shuffle(rows)

    with open(out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(["id", "image_file", "title_fr", "title", "image_gold", "title_category", "kind", "human_label"])
        for i, (img, ic, t, tc, kind) in enumerate(rows, 1):
            w.writerow([i, img, FR.get(t, ""), t, ic, tc, kind, ""])
    print(f"{len(rows)} paires -> {out}")
    print("Étiquette la colonne human_label (c / i / ?) en regardant les images dans data/test_images/.")
    print("Ensuite : python scripts/eval_hard_pairs.py")


if __name__ == "__main__":
    main()
