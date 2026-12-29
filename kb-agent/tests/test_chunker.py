from kb.chunker import chunk_note, pack, split_sections
from kb.vault import parse_note


def test_chunks_follow_headings(vault):
    chunks = chunk_note(parse_note(vault, vault / "Напої" / "Чай.md"))
    assert [c.heading for c in chunks] == ["Чай", "Чай > Заварювання", "Чай > Зберігання"]
    assert [c.id for c in chunks] == [f"Напої/Чай.md::{n}" for n in range(3)]


def test_embed_text_has_context_without_wikilinks(vault):
    chunk = chunk_note(parse_note(vault, vault / "Напої" / "Чай.md"))[1]
    assert chunk.embed_text.startswith("Нотатка: Чай, чорний чай\nРозділ: Чай > Заварювання\n")
    assert "про воду" in chunk.embed_text
    assert "[[Вода" not in chunk.embed_text
    assert "[[Вода|про воду]]" in chunk.text


def test_comment_in_code_block_is_not_a_heading():
    assert split_sections("## А\n```\n# коментар\n```\nтекст") == [
        ("А", "```\n# коментар\n```\nтекст")
    ]


def test_sibling_heading_replaces_previous():
    sections = split_sections("# Н\n## А\n1\n### Б\n2\n## В\n3")
    assert [heading for heading, _ in sections] == ["Н > А", "Н > А > Б", "Н > В"]


def test_pack_respects_limit_and_keeps_all_words():
    paragraphs = ["а" * 30, "слово " * 40, "б" * 30]
    parts = pack([p.strip() for p in paragraphs], 100)
    assert max(len(p) for p in parts) <= 100
    assert " ".join(parts).split() == " ".join(paragraphs).split()
