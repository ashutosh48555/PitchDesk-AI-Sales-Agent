from evals.retrieval import evaluate


def test_evaluation_counts_hits_and_misses():
    documents = {"a.txt": "Pottery Basics\nFee: INR 500.", "b.txt": "Chess Openings\nFee: INR 900."}
    result = evaluate(documents, ["Pottery Basics", "Chess Openings", "Sailing"], ("Tell me about {title}",))
    assert result["questions"] == 3
    assert result["hit@1"] == result["hit@4"] == 0.667
    assert result["missed"] == ["Tell me about Sailing"]
