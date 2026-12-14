from metadata.verify import verify


def register(mcp):
    @mcp.tool()
    def verify_metadata(source: str | None = None, date: str | None = None,
                        url: str | None = None, title: str | None = None,
                        text: str | None = None) -> dict:
        """Check, without any model, that an article's metadata is plausible.

        Call it with the fields returned by get_article: source, date, title and
        text (url is optional; get_article does not return it, so omit it).
        Checks: missing, unreadable, future or too old date; invalid URL; source
        that does not match the URL domain; future year cited in title or text.
        Returns verdict ("cohérente" | "indéterminée" | "suspecte"), a list of
        issues (code, severity, message) and the rule applied.
        It does NOT say whether the article is true or false, only whether its
        metadata are consistent. If the verdict is "indéterminée", do not conclude.
        """
        return verify(source, date, url, title, text)
