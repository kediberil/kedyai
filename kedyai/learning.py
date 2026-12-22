"""Local feedback, evaluation and reversible fine-tuning for the bundled KedyAI."""
import json
import math
from pathlib import Path
import uuid

import torch

from kedyai.chat import DEFAULT_SYSTEM, load_model_and_tokenizer
from kedyai.dataset import ChatSFTDataset, format_chat_prompt
from kedyai.train import save_checkpoint

CHECKS = [
    ("On iki eksi beş kaçtır?", ("7", "yedi")),
    ("Üç kere dört kaç eder?", ("12", "on iki")),
    ("Türkiye'nin başkenti hangi şehir?", ("ankara",)),
    ("Dünya hangi yıldızın çevresinde döner?", ("güneş",)),
    ("Pazartesiden sonraki gün hangisi?", ("salı",)),
    ("Soğuk kelimesinin zıt anlamı nedir?", ("sıcak",)),
    ("Bir üçgenin kaç kenarı vardır?", ("üç","3")),
    ("Bir saat kaç dakika eder?", ("60", "altmış")),
]


def key(s):
    return " ".join(s.replace("İ","i").replace("I","ı").lower().split())


def messages(q, a):
    return [{"role":"system","content":DEFAULT_SYSTEM},
            {"role":"user","content":q},{"role":"assistant","content":a}]


class Learning:
    def __init__(self, db, folder, base):
        self.db, self.folder, self.base = db, Path(folder), Path(base)
        db.executescript("""
        CREATE TABLE IF NOT EXISTS feedback(
            prompt TEXT PRIMARY KEY, question TEXT, answer TEXT, chat INTEGER, approved INTEGER);
        CREATE TABLE IF NOT EXISTS versions(
            id TEXT PRIMARY KEY, parent TEXT, metrics TEXT);
        CREATE TABLE IF NOT EXISTS active(single INTEGER PRIMARY KEY, version TEXT);
        INSERT OR IGNORE INTO active VALUES(1,'base');
        CREATE TABLE IF NOT EXISTS reports(stamp TEXT DEFAULT CURRENT_TIMESTAMP, result TEXT);
        """)

    def rate(self,cid,q,a,approved):
        if not q.strip() or (approved and not a.strip()):
            raise ValueError("Soru ve yanıt boş olamaz.")
        with self.db:
            self.db.execute("INSERT OR REPLACE INTO feedback VALUES(?,?,?,?,?)",
                            (key(q),q.strip(),a.strip() if approved else "",cid,int(approved)))

    def recall(self,q):
        row=self.db.execute("SELECT answer FROM feedback WHERE prompt=? AND approved=1",(key(q),)).fetchone()
        return row[0] if row else None

    def pairs(self):
        return self.db.execute("SELECT question,answer FROM feedback WHERE approved=1 ORDER BY rowid").fetchall()

    def active(self):
        return self.db.execute("SELECT version FROM active WHERE single=1").fetchone()[0]

    def path(self, version):
        if version=="base":
            return self.base
        return self.folder/"versions"/uuid.UUID(version).hex/"checkpoint.pt"

    def revert(self):
        old=self.active()
        if old=="base":
            return
        row=self.db.execute("SELECT parent FROM versions WHERE id=?",(old,)).fetchone()
        prev=row[0] if row and self.path(row[0]).is_file() else "base"
        with self.db:
            self.db.execute("UPDATE active SET version=? WHERE version=?",(prev,old))

    def finish(self,old,pairs,version,metrics):
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            if self.active()!=old or self.pairs()!=pairs:
                raise RuntimeError("Veriler veya model değişti. Eğitim iptal edildi.")
            if version:
                self.db.execute("INSERT INTO versions VALUES(?,?,?)",(version,old,metrics))
                self.db.execute("UPDATE active SET version=?",(version,))
            self.db.execute("INSERT INTO reports(result) VALUES(?)",(metrics,))

    def export(self,path):
        with Path(path).open("w",encoding="utf8") as out:
            for q,a in self.pairs():
                out.write(json.dumps({"messages":messages(q,a)},ensure_ascii=False)+"\n")


def prepare(tok,limit,pairs):
    rows=[]
    for q,a in pairs:
        row=messages(q,a)
        size=sum(2+len(tok.encode(m["content"],allow_special=False)) for m in row)
        if size>limit+1:
            raise ValueError("Yanıt veya soru çok uzun. Kısaltıp yeniden onayla: "+q[:42])
        rows.append(row)
    return ChatSFTDataset.from_messages(rows,tok,limit)


def batch(ds,i):
    x,y=ds[i]
    end=int((y!=-100).nonzero()[-1].item())+1
    return x[None,:end],y[None,:end]


@torch.no_grad()
def loss_on(model,ds):
    return sum(model(*batch(ds,i))[1].item() for i in range(len(ds)))/len(ds)


@torch.no_grad()
def examine(model,tok,tests):
    import re
    from kedyai.tokenizer import EOS_ID
    passed=[]
    for q,expected in tests:
        prompt=format_chat_prompt(messages(q,"")[:-1],add_generation_prompt=True)
        ids=tok.encode(prompt,allow_special=True)
        out=model.generate(torch.tensor([ids]),max_new_tokens=14,temperature=0,eos_id=EOS_ID)
        text=key(tok.decode(out[0,len(ids):].tolist(),skip_special=True))
        passed.append(any(re.search(r"(?<!\w)"+re.escape(w)+r"(?!\w)",text) for w in expected))
    return passed


def improves(old,new):
    return (all(math.isfinite(x) for x in [old[0],old[1],new[0],new[1]])
            and new[0]<old[0] and new[1]<=old[1]*1.005
            and all(not a or b for a,b in zip(old[2],new[2],strict=True)))


def learn(store,notify,stop,train=True):
    torch.set_num_threads(2)
    old=store.active()
    ck=store.path(old)
    pairs=store.pairs()
    if train and not pairs:
        raise ValueError("Önce en az bir yanıtı onayla.")
    held=[(q,a) for q,a in CHECKS if key(q) not in {key(p) for p,_ in pairs}]
    if len(held)<4:
        raise ValueError("Bağımsız sınama sorusu yetersiz.")
    notify(5,"Mevcut model yükleniyor")
    model,tok=load_model_and_tokenizer(ck,ck.with_name("tokenizer.json"),torch.device("cpu"))
    limit=model.config.max_seq_len
    tests=prepare(tok,limit,[(q,a[0]) for q,a in held])
    data=prepare(tok,limit,pairs) if train else None

    def measure():
        model.eval()
        return (loss_on(model,data) if data else 0,loss_on(model,tests),examine(model,tok,held))

    def summary(r):
        return f"Doğru anahtar {sum(r[2])}/{len(held)} · test kaybı {r[1]:.4f}"

    notify(10,"Matematik, dil ve bilgi soruları deneniyor")
    before=measure()
    if stop.is_set():
        raise InterruptedError()
    if not train:
        report=summary(before)
        store.finish(old,pairs,None,report)
        return report

    # Only adapt the last block. No optimizer state or GPU dependency in the desktop package.
    model.requires_grad_(False)
    layer=model.blocks[-1]
    layer.requires_grad_(True)
    steps=len(data)*2
    for step in range(steps):
        if stop.is_set():
            raise InterruptedError()
        layer.zero_grad(set_to_none=True)
        _,loss=model(*batch(data,step%len(data)))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(layer.parameters(),1.,error_if_nonfinite=True)
        with torch.no_grad():
            for p in layer.parameters():
                if p.grad is not None:
                    p.add_(p.grad,alpha=-.002)
        notify(20+int(55*(step+1)/steps),f"Adım {step+1}/{steps} · kayıp {loss.item():.4f}")
    notify(80,"Aday sürüm karşılaştırılıyor")
    after=measure()
    report=(summary(before)+"\n"+summary(after)+
            f"\nÖrnek kaybı {before[0]:.4f} → {after[0]:.4f}")
    if stop.is_set():
        raise InterruptedError()
    if not improves(before,after):
        report="Aday elendi. Mevcut sürüm korundu.\n"+report
        store.finish(old,pairs,None,report)
        return report
    notify(95,"Yeni sürüm diske yazılıyor")
    version=uuid.uuid4().hex
    path=store.path(version)
    path.parent.mkdir(parents=True,exist_ok=False)
    try:
        tok.save(path.with_name("tokenizer.json"))
        save_checkpoint(path,model,model.config,"desktop",steps,after[1],tokenizer=tok)
        check,_=load_model_and_tokenizer(path,path.with_name("tokenizer.json"),torch.device("cpu"))
        if abs(loss_on(check,tests)-after[1])>1e-4:
            raise ValueError("Disk doğrulaması başarısız.")
        if stop.is_set():
            raise InterruptedError()
        report="Yeni sürüm etkin · "+version[:8]+"\n"+report
        store.finish(old,pairs,version,report)
        return report
    except Exception:
        path.unlink(missing_ok=True)
        path.with_name("tokenizer.json").unlink(missing_ok=True)
        raise
