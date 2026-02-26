from layered_vector_search.normalization import attribute_similarity


def test_attribute_similarity_weights_change_priority():
    query = {"horsepower_hp": 200, "transmission": "automatic"}

    # Candidate A: perfect horsepower, wrong transmission.
    candidate_a = {"horsepower_hp": 200, "transmission": "manual"}
    # Candidate B: weaker horsepower, perfect transmission.
    candidate_b = {"horsepower_hp": 120, "transmission": "automatic"}

    unweighted_a = attribute_similarity(query, candidate_a)
    unweighted_b = attribute_similarity(query, candidate_b)
    assert unweighted_b > unweighted_a

    weighted = {"horsepower_hp": 3.0, "transmission": 1.0}
    weighted_a = attribute_similarity(query, candidate_a, attribute_weights=weighted)
    weighted_b = attribute_similarity(query, candidate_b, attribute_weights=weighted)
    assert weighted_a > weighted_b


def test_zero_weight_ignores_field():
    query = {"horsepower_hp": 200, "transmission": "automatic"}
    candidate = {"horsepower_hp": 200, "transmission": "manual"}

    score = attribute_similarity(
        query,
        candidate,
        attribute_weights={"horsepower_hp": 1.0, "transmission": 0.0},
    )
    assert score == 1.0
