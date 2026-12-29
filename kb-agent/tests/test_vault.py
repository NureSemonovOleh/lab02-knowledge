import pytest

from kb.check_vault import check_vault
from kb.vault import iter_notes, parse_note, resolve_note_path, strip_wikilinks


def test_properties_links_and_tags(vault):
    note = parse_note(vault, vault / "Напої" / "Чай.md")
    assert (note.path, note.title, note.aliases) == ("Напої/Чай.md", "Чай", ["чорний чай"])
    assert note.tags == ["напої", "чай", "зберігання"]  # властивість і #тег у тексті
    assert note.links == ["Вода", "Кава"]  # посилання з блоку коду не враховано
    assert note.properties["source"] == "тестові дані"


def test_tags_may_be_a_string(vault):
    assert parse_note(vault, vault / "Напої" / "Вода.md").tags == ["напої"]


def test_service_folders_are_skipped(vault):
    assert [n.title for n in iter_notes(vault)] == ["Хліб", "Вода", "Кава", "Чай"]


def test_strip_wikilinks():
    assert strip_wikilinks("[[А]], [[А|б]], [[А#Р]], [[А#Р|в]]") == "А, б, А, в"


@pytest.mark.parametrize("name", ["Напої/Чай.md", "Напої/Чай", "чай", "[[Чай#Заварювання]]"])
def test_resolve_note(vault, name):
    assert resolve_note_path(vault, name) == vault / "Напої" / "Чай.md"


@pytest.mark.parametrize(
    "name", ["../secret.md", "Напої/../../secret", "/etc/passwd", ".obsidian/service.md", "", "\0"]
)
def test_path_outside_vault_is_rejected(vault, name):
    (vault.parent / "secret.md").write_text("таємниця", encoding="utf-8")
    with pytest.raises(ValueError):
        resolve_note_path(vault, name)


def test_symlink_outside_vault_is_rejected(vault):
    secret = vault.parent / "secret.md"
    secret.write_text("таємниця", encoding="utf-8")
    (vault / "Напої" / "Лінк.md").symlink_to(secret)
    with pytest.raises(ValueError):
        resolve_note_path(vault, "Напої/Лінк.md")
    with pytest.raises(FileNotFoundError):
        resolve_note_path(vault, "Лінк")


def test_check_vault_reports_problems(vault):
    (vault / "Напої" / "Порожня.md").write_text("# Порожня\n\n[[Нема]]\n", encoding="utf-8")
    problems = "\n".join(check_vault(vault))
    assert "нотаток 5, потрібно щонайменше 15" in problems
    assert "Напої/Порожня.md: порожня властивість source" in problems
    assert "Напої/Порожня.md: посилання на неіснуючу нотатку «нема»" in problems
    assert "ізольована нотатка «порожня»" in problems
    assert "Чай.md" not in problems
