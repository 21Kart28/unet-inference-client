from PySide6.QtWidgets import QLabel

from unet_inference_client import shortcuts
from unet_inference_client.shortcuts_dialog import ShortcutsDialog


def test_dialog_lists_exactly_the_shortcuts_in_the_table(qt_app):
    dialog = ShortcutsDialog()
    texts = [label.text() for label in dialog.findChildren(QLabel)]
    shown = list(zip(texts[0::2], texts[1::2]))
    assert shown == shortcuts.table()
    assert ("F1", "Show this list of shortcuts") in shown
    assert shown[-1] == ("Ctrl+1 to Ctrl+8", "Switch tab, in the order shown")


def test_readme_table_matches_the_shortcut_table():
    readme = open("README.md", encoding="utf-8").read()
    for keys, description in shortcuts.table():
        assert f"| {keys} | {description} |" in readme
