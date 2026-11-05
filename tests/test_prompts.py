from transcribe_mcp.prompts import build_prompt


def test_no_terms_means_no_prompt():
    assert build_prompt(None) == ""
    assert build_prompt(["  ", ""]) == ""


def test_terms_deduplicated_and_capped():
    p = build_prompt(["Eigenvector", "eigenvector", "Gram–Schmidt", "  lambda  "])
    assert p == "Eigenvector, Gram–Schmidt, lambda."
    assert len(build_prompt([f"term{i}" for i in range(500)])) <= 401
