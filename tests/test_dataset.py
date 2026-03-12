from src.dataset import LABELS_V1, build_label_mappings


def test_build_label_mappings_keeps_v1_order() -> None:
    label2id, id2label, ordered_labels = build_label_mappings(["chat", "fault", "consult"])
    assert ordered_labels == ["fault", "consult", "chat"]
    assert label2id["fault"] == 0
    assert id2label[2] == "chat"
    assert set(ordered_labels).issubset(set(LABELS_V1))
