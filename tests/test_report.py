from src.ui.report import annotate_answer, annotated_answer_html, count_verdicts


def _item(claim, label):
    display = {"verdict": label} if label else None
    return {"claim_text": claim, "display": display, "passages": [], "error": None if label else "x"}


ANSWER = (
    "Pakistan is located in South Asia and its capital is Islamabad. "
    "Pakistan was created on 15 August 1947. "
    "K2, the world's second-highest mountain, is located in Pakistan."
)
RESULTS = [
    _item("Pakistan is located in South Asia.", "Supported"),
    _item("Islamabad is the capital of Pakistan.", "Supported"),
    _item("Pakistan was created on 15 August 1947.", "Contradicted"),
    _item("K2 is located in Pakistan.", "Not Found"),
    _item("Something that failed.", None),
]


def test_summary_counts():
    counts = count_verdicts(RESULTS)
    assert counts == {"Supported": 2, "Contradicted": 1, "Not Found": 1, "Error": 1}


def test_annotation_colours_each_sentence_by_worst_verdict():
    labels = [s["label"] for s in annotate_answer(ANSWER, RESULTS)]
    assert labels == ["Supported", "Contradicted", "Not Found"]


def test_unmatched_claims_do_not_colour_anything():
    segments = annotate_answer("The sky is blue.", [_item("Pakistan has four provinces.", "Supported")])
    assert segments[0]["label"] is None


def test_html_is_escaped_and_marked():
    html_out = annotated_answer_html("<b>x</b> Pakistan has four provinces.", [
        _item("Pakistan has four provinces.", "Supported")])
    assert "&lt;b&gt;" in html_out and "<mark" in html_out