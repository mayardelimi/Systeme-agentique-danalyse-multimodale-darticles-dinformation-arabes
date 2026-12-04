# Phase 6: Reproducible System Demonstration Instructions

## 1. Launch Backend & Web Interface
```powershell
cd c:\Users\TOSHIBA\Downloads\allmlci\Systeme-agentique-danalyse-multimodale-darticles-dinformation-arabes
.\.venv\Scripts\python.exe -m uvicorn web.app:app --host 127.0.0.1 --port 8000
```
Open `http://127.0.0.1:8000` in your browser and confirm the top-right indicator displays `MCP prêt (10 outils) · groq/openai/gpt-oss-20b`.

## 2. Verified Coherent Example (`AR01343` + `train_02047.jpg`)
- **Text category**: `finance` (confidence `0.9619`)
- **Image category**: `finance` | **BLIP caption**: `a clock hanging from a building`
- **CLIP similarity**: `0.2922` | **Status**: `coherence_elevee`
- **Synthesis**: Article classé dans la catégorie « économie / finance ». Résumé : تحركت بنوك مركزية على المستوى العالمي للحفاظ على تدفق الائتمان بعد فترة عدم استقرار في القطاع المصرفي الأمريكي وعملية دمج بنك كريدي سويس. فقد أعلنت ستة بنوك مركزية، من بينها بنك إنجلترا، أنها ستعمل على تعزيز تدفق الدولار الأمريكي عبر النظام المالي العالمي. L'image (légende automatique en anglais : « a clock hanging from a building ») est cohérente avec le contenu de l'article.

## 3. Verified Contradictory Example (`AR00696` + `train_01034.jpg`)
- **Text category**: `politics` (confidence `0.9599`)
- **Image category**: `sports` | **BLIP caption**: `serena and serena williams`
- **CLIP similarity**: `0.2173` | **Status**: `coherence_faible`
- **Alerts**: ["Erreur LLM (agent_texte : RateLimitError) : repli vers l'exécution déterministe.", "Outil « classify_text » non appelé par l'agent : exécuté par l'orchestrateur.", "Outil « analyze_text » non appelé par l'agent : exécuté par l'orchestrateur.", "Erreur LLM (agent_image : RateLimitError) : repli vers l'exécution déterministe.", "Outil « analyze_image » non appelé par l'agent : exécuté par l'orchestrateur.", "Outil « calculate_similarity » non appelé par l'agent : exécuté par l'orchestrateur.", "Erreur LLM (agent_fusion : RateLimitError) : repli vers l'exécution déterministe.", "Outil « check_coherence » non appelé par l'agent : exécuté par l'orchestrateur.", 'Entités nommées non calculées (NER indisponible).', 'analyse_texte: ner_unavailable: entities could not be computed; do not report entities', "Incohérence texte-image : l'article relève de « politique » alors que l'image relève de « sport » (similarité CLIP : 0.217). L'image ne doit pas être utilisée comme preuve.", "Outil « fuse_results » non appelé par l'agent : exécuté par l'orchestrateur."]
- **Synthesis (text-only)**: Article classé dans la catégorie « politique ». Résumé : حاولت معرفة ما كان يحدث حقا في اليمن من لندن، لكن ذلك كان شبه مستحيل، إذ أن الحوثيين فرضوا قيوداً شاملة على جميع المناطق التي يسيطرون عليها فلم يتسرب منها أي خبر يخص كورونا. ورغم أن الشباب في معظم  بلدان العالم هم أقل عرضة لمخاطر كورونا إلا أن الأمر ليس كذلك في اليمن. Alerte : incohérence texte-image. Synthèse fondée sur le texte seul ; l'image n'est pas utilisée et ne doit pas être utilisée comme preuve.