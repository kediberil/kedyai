import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from kedyai.collect_tr import ingest
from kedyai.dataset import PretrainDataset, ChatSFTDataset
from kedyai.github_sync import GitHubAutoSync
from kedyai.local_assistant import Library, answer, read_document
from kedyai.master_trainer import run_master_trainer, ShardHarvester
from kedyai.tokenizer import ByteBPETokenizer
from kedyai.train import split_dataset, main, tokenizer_id, verify_tokenizer


def test_pretrain_holdout():
    ds = PretrainDataset(list(range(1025)),128,64)
    a,b = split_dataset(ds,42)
    assert set(a.tokens).isdisjoint(b.tokens)
    assert a.tokens+b.tokens == ds.tokens


def test_repeated_sft():
    ds = ChatSFTDataset([([1,2],[2,3])]*10 + [([1,4],[4,5])]*10)
    a,b = split_dataset(ds,42)
    assert len(a)==len(b)==10
    assert a[0][0].tolist()!=b[0][0].tolist()


def test_same_size_tokenizer():
    a,b=ByteBPETokenizer(),ByteBPETokenizer()
    a.train(["aa"]*10,vocab_size=263)
    b.train(["bb"]*10,vocab_size=263)
    assert a.vocab_size==b.vocab_size
    with pytest.raises(ValueError,match="kimliği"):
        verify_tokenizer({"config":{"vocab_size":263},"tokenizer_id":tokenizer_id(a)},b)


def test_resume_steps(tmp_path):
    args=["--mode","pretrain","--size","nano","--data","data/sample_pretrain.txt","--steps","1",
          "--batch-size","1","--vocab-size","300","--out-dir",str(tmp_path)]
    main(args)
    ck=tmp_path/"checkpoint_last.pt"
    main(args+["--resume",str(ck)])
    data=torch.load(ck,map_location="cpu",weights_only=True)
    assert data["step"]==2
    assert next(iter(data["training"]["optimizer"]["state"].values()))["step"].item()==2


def test_threshold_and_restart(tmp_path,monkeypatch):
    def clone(self,args,cwd):
        d=Path(args[-1])/"shards"
        d.mkdir(parents=True)
        for j in range(n):
            rows=[json.dumps(dict(id=str(i),pretrain_text=f"sample {i}")) for i in range(j*5,j*5+5)]
            (d/f"{j}.jsonl").write_text("\n".join(rows))
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(ShardHarvester,"discover_worker_branches",lambda self:["shards/test"])
    monkeypatch.setattr(ShardHarvester,"_run_git",clone)
    def run():
        return run_master_trainer(repo_url="local",out_dir=tmp_path,cycles=1,min_items_to_train=10,
                                  enable_github_sync=False,size="nano",pretrain_steps=1,sft_steps=0,
                                  batch_size=1,vocab_size=300,grad_accum=1)
    n=1
    assert run()["trained_cycles"]==0
    assert not (tmp_path/"processed_shards.txt").exists()
    n=2
    assert run()["total_ingested_items"]==10
    files=GitHubAutoSync("local","local","dummy",[tmp_path])._find_latest_checkpoint()[1]
    assert {"processed_shards.txt","seen_hashes.txt"}<={p.name for p in files}
    for f in ("processed_shards.txt","seen_hashes.txt"):
        (tmp_path/f).unlink()
    assert run()["trained_cycles"]==0


def test_curation(tmp_path):
    text=Path("data/sample_pretrain.txt").read_text(encoding="utf8").split("\n\n")[0]
    out=tmp_path/"tr.jsonl"
    item={"text":text,"source":"test"}
    assert ingest([item,item,{"text":"x"},{"text":text+" mail@example.org"}],out)=={
        "accepted":1,"duplicate":1,"short":1,"contact":1}
    assert ingest([item],out)=={"duplicate":1}


def test_local_memory(tmp_path):
    path=tmp_path/"memory.db"
    lib=Library(path)
    a,b=lib.new(),lib.new()
    lib.index(a,"a.txt","Van gölü Türkiye sınırları içindedir.")
    lib.index(0,"Not","Favori rengim mavi")
    lib.add(a,"user","Van gölü")
    lib.db.close()
    lib=Library(path)
    assert not lib.search(b,"Van gölü")
    assert lib.search(b,"favori")[0][2].endswith("mavi")
    assert "Türkiye" in answer(None,lib.history(a),lib.search(a,"Van gölü"),{})
    lib.remove(0,"Not")
    assert not lib.search(b,"favori")
    lib.drop(a)
    assert not lib.history(a) and not lib.sources(a)
    lib.db.close()


def test_local_model_prompt():
    import http.client
    from unittest.mock import patch
    with patch.object(http.client,"HTTPConnection") as mock:
        response=mock.return_value.getresponse.return_value
        response.status=200
        response.read.return_value=b'{"message":{"content":"ok"}}'
        result=answer("ollama",[("user","soru")],[("kitap",1,"alinti")],{"model":"local"})
        assert "kitap" in result
        assert "alinti" in mock.return_value.request.call_args.args[2].decode()
