"""Check same-document replacement in the dedicated HW06 store."""
import json

from ragcore import config
from ragcore.pipeline import RagPipeline, doc_id_for_path
from steps._util import banner


def main():
    out = banner("step4_update", "Step 4  同库重复写入")
    series = out.parents[3]
    stamp = series / "build2/output/steps/step4_index/kb_name.txt"
    if not stamp.exists() or config.CHROMA_DIR != series.parents[1] / "private/runtime" / series.name / "chroma":
        raise RuntimeError("Run via the HW06 isolated runner after build2.")
    kb = stamp.read_text().strip()
    pipe = RagPipeline(backend="bge")
    store = pipe.store
    source = next(config.DOCS_DIR.glob("01_*"))
    key = doc_id_for_path(source)
    before = store.get_chunks(kb, limit=1000)
    old = store.list_docs(kb)
    match = next(doc for doc in old if doc["doc_id"] == key)
    print("集合", kb, "目标", source.name, key, "写入前", match["added_at"])
    result = pipe.add_files([source], kb)
    after = store.get_chunks(kb, limit=1000)
    docs = store.list_docs(kb)
    target = next(doc for doc in docs if doc["doc_id"] == key)
    print("本次写入", result["total_chunks"], "块，写入后", target["added_at"])
    print(f"文档 {len(old)} → {len(docs)}   分块 {len(before)} → {len(after)}")
    assert result["failed"] == [] and before == after
    assert len(before) == 35 and len(docs) == len(old) == 10
    assert match["added_at"] != target["added_at"] and result["total_chunks"] == target["chunks"]
    assert [d for d in old if d["doc_id"] != key] == [d for d in docs if d["doc_id"] != key]
    renamed = source.with_name("renamed.md")
    print("仅模拟新路径，未移动源文件", doc_id_for_path(renamed), "与原 ID 不同")
    assert doc_id_for_path(renamed) != key
    (out / "reinsert.json").write_text(json.dumps({
        "collection": kb, "source": source.name, "doc_id": key,
        "old": match["added_at"], "new": target["added_at"], "written": result["total_chunks"],
        "before": len(before), "after": len(after), "identical_chunks": before == after
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print("UPDATE_OK  块号、内容及其他文档记录不变")


if __name__ == "__main__":
    main()
