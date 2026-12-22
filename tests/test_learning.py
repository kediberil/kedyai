import json
import sqlite3
from threading import Event
from unittest.mock import patch

import pytest

from kedyai.learning import Learning, improves, learn, prepare
from kedyai.model import KedyConfig, KedyLLM
from kedyai.teacher import suggest, MODEL
from kedyai.tokenizer import ByteBPETokenizer
from kedyai.train import save_checkpoint


@pytest.fixture
def store(tmp_path):
    conn=sqlite3.connect(tmp_path/"kedyai.sqlite")
    s=Learning(conn,tmp_path,tmp_path/"original"/"checkpoint.pt")
    yield s
    conn.close()


def test_rate_recall_export(store,tmp_path):
    store.rate(1,"İYİ   misin?", "Evet.",True)
    assert store.recall("iyi misin?")=="Evet."
    store.rate(1,"İyi misin?", "İyiyim.",True)
    store.rate(2,"başka soru","yanlış bilgi",False)
    dst=tmp_path/"examples.jsonl"
    store.export(dst)
    assert json.loads(dst.read_text(encoding="utf8"))["messages"][-1]["content"]=="İyiyim."
    assert len(store.pairs())==1
    store.rate(1,"İyi misin?", "",False)
    assert store.recall("İyi misin?") is None and not store.pairs()


def test_draft_not_approved(store):
    with patch("kedyai.teacher.request",side_effect=[
        {"models":[{"name":MODEL}]},{"message":{"content":"beş"}}]) as call:
        assert suggest("2+3?")=="beş"
        body=call.call_args.args[1]
        assert body["model"]==MODEL
        assert len(body["messages"])==2
        assert store.pairs()==[]


def test_teacher_missing():
    with patch("kedyai.teacher.request",return_value={"models":[]}):
        with pytest.raises(RuntimeError,match="bulunamadı"):
            suggest("deneme")


def test_gate():
    base=(3.,4.,[True,False])
    assert improves(base,(2.,4.,[True,True]))
    assert not improves(base,(2.,4.,[False,True]))
    assert not improves(base,(2.,4.1,[True,True]))
    assert not improves(base,(3.,4.,[True,True]))
    assert not improves(base,(float("nan"),4.,[True,True]))


def test_concurrent_edit_keeps_active(store):
    store.rate(1,"deneme","yeni",True)
    with pytest.raises(RuntimeError):
        store.finish("base",[], "abc", "stale")
    assert store.active()=="base"


def test_empty_and_long(store):
    with pytest.raises(ValueError,match="onayla"):
        learn(store,lambda *a: None,Event())
    with pytest.raises(ValueError,match="uzun"):
        prepare(ByteBPETokenizer(),128,[("test","x"*300)])


def test_candidate_and_revert(store):
    tok=ByteBPETokenizer()
    cfg=KedyConfig(vocab_size=tok.vocab_size,n_heads=2,d_model=16,d_ff=32,n_layers=1,max_seq_len=256)
    model=KedyLLM(cfg)
    save_checkpoint(store.base,model,cfg,"test",0,2.,tokenizer=tok)
    tok.save(store.base.with_name("tokenizer.json"))
    original=store.base.read_bytes()
    store.rate(2,"Nasılsın?","İyiyim.",True)
    with patch("kedyai.learning.improves",return_value=True):
        learn(store,lambda *a:None,Event())
    active=store.active()
    assert active!="base" and store.path(active).exists()
    with patch("kedyai.learning.improves",return_value=False):
        assert "elendi" in learn(store,lambda *a:None,Event())
    assert store.active()==active
    cancel=Event()
    cancel.set()
    with pytest.raises(InterruptedError):
        learn(store,lambda *a:None,cancel)
    assert store.active()==active
    store.revert()
    assert store.active()=="base"
    assert store.base.read_bytes()==original
