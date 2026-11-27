from tools.convert.recipes import bonsai25_dspine


def test_pq2_recipe_imports_text_then_dflash_companions(monkeypatch):
    calls = []
    monkeypatch.setattr(
        bonsai25_dspine,
        "bonsai2_27b_ternary",
        lambda model, recipe, sources: calls.append("text"),
    )
    monkeypatch.setattr(
        bonsai25_dspine,
        "_companions",
        lambda model, recipe, sources: calls.append("companions"),
    )

    bonsai25_dspine.configure(object(), object(), object())

    assert calls == ["text", "companions"]


def test_ptq1_recipe_imports_text_then_dflash_companions(monkeypatch):
    calls = []
    monkeypatch.setattr(
        bonsai25_dspine,
        "bonsai2_27b_ptq1",
        lambda model, recipe, sources: calls.append("text"),
    )
    monkeypatch.setattr(
        bonsai25_dspine,
        "_companions",
        lambda model, recipe, sources: calls.append("companions"),
    )

    bonsai25_dspine.configure_ptq1(object(), object(), object())

    assert calls == ["text", "companions"]
