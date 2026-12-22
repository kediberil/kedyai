"""KedyAI desktop. Run from the repository root."""
import json
import os
from pathlib import Path
from kedyai.learning import Learning, key, learn
from kedyai.teacher import suggest
from threading import Event
import sqlite3
from tkinter import ttk
from queue import Queue, Empty
from threading import Thread
import sys
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog
import uuid

from kedyai.local_assistant import Library, answer, terms, read_document

BASE = Path(__file__).resolve().parent
HOME = Path(os.getenv("LOCALAPPDATA", Path.home())) / "KedyAI"
BG, SIDE, CARD = "#16191f", "#101217", "#232830"
TEXT, SUB, MINT = "#f1f4f7", "#aab3c0", "#76e2c4"
FONT = "Segoe UI"


def label(parent, text, size=10, color=TEXT, bold=False, **kwargs):
    return tk.Label(parent, text=text, font=(FONT,size,"bold" if bold else "normal"),
                    bg=parent["bg"], fg=color, **kwargs)


def button(parent, text, action, primary=False, flat=False):
    bg = MINT if primary else parent["bg"] if flat else CARD
    fg = "#112722" if primary else TEXT
    b = tk.Button(parent, text=text, command=action, relief="flat", bd=0, padx=13, pady=9,
                  bg=bg, fg=fg, font=(FONT,10,"bold" if primary else "normal"), cursor="hand2",
                  activebackground="#41947f" if primary else "#38434b",activeforeground=TEXT)
    b.bind("<Enter>",lambda e:b.configure(bg="#9cf7da" if primary else "#343d47"))
    b.bind("<Leave>",lambda e:b.configure(bg=bg))
    return b


def cat(parent, size):
    c = tk.Canvas(parent, width=size,height=size,bg=parent["bg"],highlightthickness=0)
    def pt(*args):
        return [x*size/64 for x in args]
    c.create_polygon(*pt(6,8,22,17,42,17,58,8,58,40,50,53,32,59,14,53,6,40),fill=MINT)
    for x in (21,43):
        c.create_oval(*pt(x-2,29,x+2,37),fill=SIDE,outline="")
    c.create_line(*pt(26,42,30,44,32,41,34,44,38,42),width=2,fill=SIDE,smooth=True)
    return c


class Desktop:
    def __init__(self, root, folder):
        self.root = root
        root.title("KedyAI")
        root.geometry("1100x740")
        root.minsize(890,590)
        root.configure(bg=BG)
        folder.mkdir(parents=True,exist_ok=True)
        self.lib = Library(folder / "kedyai.sqlite")
        self.school=Learning(self.lib.db,folder,BASE/"models/checkpoint.pt")
        self.events=Queue()
        self.stop=Event()
        self.examples = {}
        for row in (BASE/"data/sample_chat.jsonl").read_text(encoding="utf8").splitlines():
            msgs = json.loads(row)["messages"]
            self.examples[tuple(terms(msgs[-2]["content"]))] = msgs[-1]["content"]
        self.busy = False
        self.queue = Queue()
        self.current = None
        self.loaded = None
        side = tk.Frame(root,bg=SIDE,width=240)
        side.pack(side="left",fill="y")
        side.pack_propagate(False)
        brand = tk.Frame(side,bg=SIDE)
        brand.pack(fill="x",padx=19,pady=(22,24))
        cat(brand,34).pack(side="left")
        label(brand," KedyAI",17,bold=True).pack(side="left")
        button(side,"＋   Yeni sohbet",self.new,True).pack(fill="x",padx=16)
        label(side,"SOHBETLER",9,SUB,True).pack(anchor="w",padx=20,pady=(28,8))
        self.listbox = tk.Listbox(side,bg=SIDE,fg=SUB,font=(FONT,11),selectbackground="#243e39",
                                  selectforeground=MINT,highlightthickness=0,bd=0,activestyle="none",exportselection=False)
        self.listbox.configure(height=4)
        self.listbox.pack(fill="both",expand=True,padx=15)
        self.listbox.bind("<<ListboxSelect>>",self.select)
        button(side,"Sohbeti sil",self.drop,flat=True).pack(anchor="w",padx=9)
        tk.Frame(side,height=1,bg=CARD).pack(fill="x",padx=18,pady=10)
        button(side,"Hafızam",lambda:self.manage(True)).pack(fill="x",padx=16)
        label(side,"●   Yerel depolama",9,MINT).pack(anchor="w",padx=22,pady=17)

        main = tk.Frame(root,bg=BG)
        main.pack(fill="both",expand=True)
        top = tk.Frame(main,bg=BG)
        top.pack(fill="x",padx=24,pady=18)
        self.mode = tk.StringVar(value="Yerel arama")
        self.models = {"Yerel arama":None}
        if (BASE/"models/checkpoint.pt").is_file():
            self.models["KedyAI · Deneysel"] = BASE/"models/checkpoint.pt"
            self.mode.set("KedyAI · Deneysel")
        picker = tk.Menubutton(top,textvariable=self.mode,indicatoron=True,relief="flat",bd=0,
                               bg=CARD,fg=TEXT,activebackground=CARD,activeforeground=MINT,
                               font=(FONT,11,"bold"),padx=14,pady=8,cursor="hand2")
        picker.pack(side="left")
        self.menu = tk.Menu(picker,tearoff=0,bg=CARD,fg=TEXT,activebackground="#324a45",font=(FONT,11))
        picker.configure(menu=self.menu)
        self.sync_model()
        self.menus()
        self.files = button(top,"Belgeler",lambda:self.manage(False))
        self.files.pack(side="right")
        button(top,"Eğitim",self.panel_open).pack(side="right",padx=8)
        self.status = label(main,"",9,SUB)
        self.status.pack(side="bottom",pady=(6,14))
        box = tk.Frame(main,bg=CARD,highlightbackground="#394049",highlightthickness=1)
        box.pack(side="bottom",fill="x",padx=36,pady=(12,0))
        self.entry = tk.Text(box,bg=CARD,fg=TEXT,insertbackground=MINT,wrap="word",height=3,
                             font=(FONT,12),relief="flat",padx=14,pady=12,undo=True)
        self.entry.pack(fill="x")
        self.entry.bind("<Return>",self.enter)
        button(box,"＋  Belge ekle",self.attach,flat=True).pack(side="left",padx=5,pady=6)
        button(box,"Gönder  ↑",self.send,True).pack(side="right",padx=10,pady=8)
        rates=tk.Frame(main,bg=BG)
        rates.pack(side="bottom",fill="x",padx=36)
        label(rates,"Son yanıt",9,SUB).pack(side="left",padx=(0,10))
        for title,action in [("Beğen / Düzelt","edit"),("Yanlış","reject"),("Öğretmene sor","teacher")]:
            button(rates,title,lambda a=action:self.feedback(a)).pack(side="left",padx=3)
        self.panel = tk.Frame(main,bg=BG)
        self.panel.pack(fill="both",expand=True,padx=36)
        self.log = tk.Text(self.panel,bg=BG,fg=TEXT,font=(FONT,12),wrap="word",relief="flat",
                           padx=6,pady=12,spacing2=4,selectbackground="#335958")
        self.log.tag_configure("assistant",foreground=MINT,font=(FONT,10,"bold"),spacing1=10,spacing3=5)
        self.log.tag_configure("user",foreground=SUB,font=(FONT,10,"bold"),spacing1=10,spacing3=5)
        self.welcome = tk.Frame(self.panel,bg=BG)
        cat(self.welcome,68).pack(pady=12)
        label(self.welcome,"Bugün neyi keşfedelim?",21,TEXT,True).pack()
        label(self.welcome,"Belgelerinde ara veya üst menüden bir sohbet modeli seç.",11,SUB).pack(pady=(6,24))
        actions = tk.Frame(self.welcome,bg=BG)
        actions.pack()
        button(actions,"Belge ekle",self.attach).pack(side="left",padx=5)
        button(actions,"Not kaydet",self.note).pack(side="left",padx=5)
        self.current = self.lib.chats()[0][0] if self.lib.chats() else self.lib.new()
        self.refresh()
        root.after(80,self.poll)

    def menus(self):
        self.menu.delete(0,"end")
        for title in self.models:
            self.menu.add_command(label=title,command=lambda t=title:self.choose(t))
        self.menu.add_separator()
        self.menu.add_command(label="KedyAI .pt aç…",command=self.browse)
        self.menu.add_command(label="Yerel Ollama modeli…",command=self.ollama)

    def choose(self,title):
        self.mode.set(title)
        self.status.configure(text="Yerel arama • Metin eşleşmeleri ve hazır yanıtlar" if self.models[title] is None
                              else "Sohbet modeli • Yanıtlar hatalı olabilir")
        self.entry.focus_set()

    def browse(self):
        p = filedialog.askopenfilename(filetypes=[("KedyAI","*.pt")])
        if p:
            path = Path(p)
            if not path.with_name("tokenizer.json").is_file():
                messagebox.showerror("KedyAI","Modelin yanında tokenizer.json bulunmalı.")
                return
            name = path.parent.name+" / "+path.name
            self.models[name] = path
            self.menus()
            self.choose(name)

    def ollama(self):
        name = simpledialog.askstring("Ollama","Bilgisayarında kurulu yerel modelin adı")
        if name and name.strip() and "cloud" not in name.lower():
            key = "Ollama · "+name.strip()
            self.models[key] = "ollama"
            self.menus()
            self.choose(key)

    def refresh(self):
        self.rows = self.lib.chats()
        self.listbox.delete(0,"end")
        for i,(cid,title) in enumerate(self.rows):
            self.listbox.insert("end","  "+title[:24])
            if cid == self.current:
                self.listbox.selection_set(i)
                self.listbox.see(i)
        self.files.configure(text=f"Belgeler  ({len(self.lib.sources(self.current))})")
        rows = self.lib.history(self.current)
        if rows:
            self.welcome.place_forget()
            self.log.pack(fill="both",expand=True)
            self.log.configure(state="normal")
            self.log.delete("1.0","end")
            for role,body in rows:
                self.log.insert("end",("Sen" if role=="user" else "KedyAI")+"\n",role)
                self.log.insert("end",body+"\n\n")
            self.log.configure(state="disabled")
            self.log.see("end")
        else:
            self.log.pack_forget()
            self.welcome.place(relx=.5,rely=.48,anchor="center")
        self.choose(self.mode.get())
        if self.busy:
            self.status.configure(text="Yanıt hazırlanıyor…")

    def select(self,event):
        ix=self.listbox.curselection()
        if ix and self.current != self.rows[ix[0]][0]:
            self.current=self.rows[ix[0]][0]
            self.entry.delete("1.0","end")
            self.refresh()

    def new(self):
        self.current=self.lib.new()
        self.entry.delete("1.0","end")
        self.refresh()

    def drop(self):
        if not self.busy and messagebox.askyesno("Sohbeti sil","Bu sohbet, belge kopyaları ve sohbete bağlı onaylı yanıtlar silinsin mi? Geçmiş eğitimler değişmez."):
            with self.lib.db:
                self.lib.db.execute("DELETE FROM feedback WHERE chat=?",(self.current,))
                self.lib.drop(self.current)
            self.sync_model()
            self.current=self.lib.chats()[0][0] if self.lib.chats() else self.lib.new()
            self.entry.delete("1.0","end")
            self.refresh()

    def attach(self):
        path = filedialog.askopenfilename(filetypes=[("Belgeler","*.pdf *.txt *.md")])
        if path:
            try:
                name=Path(path).name
                if (name,) in self.lib.sources(self.current) and not messagebox.askyesno("Belge","Aynı adlı belge değiştirilsin mi?"):
                    return
                self.lib.index(self.current,name,read_document(path))
                self.refresh()
                self.status.configure(text=name+" eklendi • Bu sohbette kullanılabilir")
            except Exception as exc:
                messagebox.showerror("Belge okunamadı",str(exc))

    def note(self):
        s=simpledialog.askstring("Hafızam","Tüm sohbetlerde aranabilecek kısa notun")
        if s and s.strip():
            self.lib.index(0,"Not "+uuid.uuid4().hex[:6],s)
            self.status.configure(text="Not kaydedildi • Hafızam bölümünde yönetebilirsin")

    def manage(self,memory):
        cid=0 if memory else self.current
        win=tk.Toplevel(self.root,bg=BG)
        win.title("Hafızam" if memory else "Sohbet belgeleri")
        win.geometry("530x400")
        win.transient(self.root)
        win.grab_set()
        label(win,"Tüm sohbetlerde aranan notlar" if memory else "Bu sohbete ait belgeler",13,bold=True).pack(pady=15)
        rows=self.lib.db.execute("SELECT name,body FROM docs WHERE chat=? AND segment=1",(cid,)).fetchall()
        lb=tk.Listbox(win,bg=CARD,fg=TEXT,bd=0,highlightthickness=0,font=(FONT,11),selectbackground="#335958")
        lb.pack(fill="both",expand=True,padx=18)
        for name,body in rows:
            lb.insert("end",body if memory else name)
        def delete():
            if lb.curselection() and messagebox.askyesno("Sil","Seçili kayıt silinsin mi?",parent=win):
                i=lb.curselection()[0]
                self.lib.remove(cid,rows.pop(i)[0])
                lb.delete(i)
                self.refresh()
        def add():
            win.destroy()
            self.note() if memory else self.attach()
        button(win,"Seçili kaydı sil",delete).pack(side="left",padx=18,pady=15)
        button(win,"Ekle",add,True).pack(side="right",padx=18,pady=15)


    def sync_model(self):
        name="KedyAI · Deneysel"
        if self.school.base.is_file():
            ck=self.school.path(self.school.active())
            if not ck.is_file() or not ck.with_name("tokenizer.json").is_file():
                self.school.revert()
                ck=self.school.path(self.school.active())
            self.models[name]=ck
        if hasattr(self,"pool"):
            self.pool.delete(0,"end")
            self.items=self.school.pairs()
            for q,_ in self.items:
                self.pool.insert("end",q)
            bad=self.lib.db.execute("SELECT count(*) FROM feedback WHERE approved=0").fetchone()[0]
            self.stats.set(f"{len(self.items)} onaylı   ·   {bad} reddedilen   ·   Sürüm {self.school.active()[:8]}")

    def last(self):
        rows=self.lib.history(self.current)
        if self.busy or len(rows)<2 or rows[-2][0]!="user" or rows[-1][0]!="assistant":
            return None
        return self.current,rows[-2][1],rows[-1][1]

    def feedback(self, action):
        pair=self.last()
        if not pair:
            self.status.configure(text="Önce bir yanıt bekle.")
            return
        cid,q,a=pair
        if action=="reject":
            self.school.rate(cid,q,"",False)
            self.sync_model()
            self.status.configure(text="Yanıt reddedildi • Eğitim havuzuna alınmayacak")
        elif action=="teacher":
            if not messagebox.askyesno("Yerel öğretmen","Sadece bu soruyu yerel Qwen2.5 Coder 7B modeline gönderip öneri alayım mı?\n\n"+q[:220]):
                return
            self.busy=True
            self.status.configure(text="Yerel öğretmen düşünüyor…")
            def ask():
                try:
                    result=suggest(q)
                    self.events.put(("draft",(cid,q,result)))
                except Exception as exc:
                    self.events.put(("error",str(exc)))
            Thread(target=ask,daemon=True).start()
        else:
            self.editor(cid,q,a)

    def editor(self,cid,q,a):
        win=tk.Toplevel(self.root,bg=BG)
        win.title("Yanıtı incele")
        win.geometry("640x490")
        win.transient(self.root)
        win.grab_set()
        label(win,"Soruyu ve yanıtı kontrol et",15,bold=True).pack(anchor="w",padx=20,pady=14)
        label(win,q[:240],11,SUB,wraplength=580,justify="left").pack(anchor="w",padx=20)
        field=tk.Text(win,bg=CARD,fg=TEXT,wrap="word",font=(FONT,11),padx=12,pady=10,
                      insertbackground=MINT,bd=0,height=7,undo=True)
        field.pack(fill="both",expand=True,padx=20,pady=12)
        field.insert("1.0",a)
        label(win,"Onaylanan yanıt tüm sohbetlerde hatırlanır ve eğitim havuzuna girer.\nKişisel bilgi ekleme. Aynı sorunun eski kaydı değişir.",10,SUB,justify="left").pack(anchor="w",padx=20)
        def save():
            text=field.get("1.0","end").strip()
            if not text:
                return
            self.school.rate(cid,q,text,True)
            self.sync_model()
            win.destroy()
            self.status.configure(text="Yanıt kaydedildi • Eğitim bölümünden yönetebilirsin")
        button(win,"Onayla ve kaydet",save,True).pack(side="right",padx=20,pady=12)
        button(win,"Vazgeç",win.destroy).pack(side="left",padx=20,pady=12)

    def panel_open(self):
        if hasattr(self,"studio"):
            self.studio.deiconify()
            self.studio.lift()
            return
        w=self.studio=tk.Toplevel(self.root,bg=BG)
        w.title("KedyAI • Öğrenme")
        w.geometry("730x595")
        w.minsize(670,540)
        w.protocol("WM_DELETE_WINDOW",w.withdraw)
        label(w,"Eğitim ve değerlendirme",17,bold=True).pack(anchor="w",padx=24,pady=(18,6))
        self.stats=tk.StringVar()
        label(w,"",11,MINT,textvariable=self.stats).pack(anchor="w",padx=24)
        self.pool=tk.Listbox(w,bg=CARD,fg=TEXT,font=(FONT,11),selectbackground="#32564d",
                             height=6,highlightthickness=0,bd=0,exportselection=False)
        self.pool.pack(fill="both",expand=True,padx=24,pady=12)
        def selected(remove=False):
            if self.busy or not self.pool.curselection():
                return
            q,a=self.items[self.pool.curselection()[0]]
            if remove:
                if messagebox.askyesno("Havuzdan kaldır","Kayıt hafızadan ve gelecek eğitimlerden kaldırılır. Önceki eğitimler değişmez. Devam edilsin mi?",parent=w):
                    with self.lib.db:
                        self.lib.db.execute("DELETE FROM feedback WHERE prompt=?",(key(q),))
                    self.sync_model()
            else:
                cid=self.lib.db.execute("SELECT chat FROM feedback WHERE prompt=?",(key(q),)).fetchone()[0]
                self.editor(cid,q,a)
        def export():
            path=filedialog.asksaveasfilename(parent=w,defaultextension=".jsonl",filetypes=[("JSONL","*.jsonl")])
            if path:
                self.school.export(path)
        tools=tk.Frame(w,bg=BG)
        tools.pack(fill="x",padx=24)
        button(tools,"Düzenle",selected).pack(side="left")
        button(tools,"Kaldır",lambda:selected(True)).pack(side="left",padx=6)
        button(tools,"JSONL kaydet",export).pack(side="right")
        label(w,"Yalnızca yerleşik KedyAI eğitilir. Kontrol soruları anahtar kelimeyle puanlanır.\nKalite düşerse aday kullanılmaz. Her kabul edilen sürüm yaklaşık 131 MB yer kaplar.",10,SUB,justify="left").pack(anchor="w",padx=24,pady=12)
        self.bar=ttk.Progressbar(w,maximum=100)
        self.bar.pack(fill="x",padx=24)
        prev=self.lib.db.execute("SELECT result FROM reports ORDER BY rowid DESC LIMIT 1").fetchone()
        self.progress=tk.StringVar(value=prev[0] if prev else "Hazır • Önce mevcut modeli test edebilirsin.")
        label(w,"",10,TEXT,textvariable=self.progress,justify="left",anchor="w",height=5,wraplength=625).pack(fill="x",padx=24,pady=4)
        actions=tk.Frame(w,bg=BG)
        actions.pack(fill="x",padx=24,pady=(4,18))
        button(actions,"Eğit ve karşılaştır",lambda:self.start(True),True).pack(side="left")
        button(actions,"Test et",lambda:self.start(False)).pack(side="left",padx=6)
        button(actions,"Durdur",self.stop.set).pack(side="left")
        button(actions,"Önceki sürüm",self.undo_model).pack(side="right")
        self.sync_model()

    def undo_model(self):
        if self.busy or self.school.active()=="base":
            return
        if messagebox.askyesno("Geri dön","Önceki KedyAI sürümünü etkinleştireyim mi? Onaylı yanıtlar korunur.",parent=self.studio):
            self.school.revert()
            self.sync_model()
            self.loaded=None
            self.progress.set("Önceki sürüme dönüldü.")

    def start(self,train):
        if self.busy:
            self.progress.set("Devam eden işlemin bitmesini bekle.")
            return
        self.busy=True
        self.stop.clear()
        self.status.configure(text="Model değerlendiriliyor…")
        self.bar["value"]=0
        self.progress.set("Hazırlanıyor…")
        def task():
            db=sqlite3.connect(self.school.folder/"kedyai.sqlite")
            try:
                store=Learning(db,self.school.folder,self.school.base)
                result=learn(store,lambda n,t:self.events.put(("step",(n,t))),self.stop,train)
                self.events.put(("done",result))
            except InterruptedError:
                self.events.put(("cancel","İptal edildi. Mevcut sürüm korundu."))
            except Exception as exc:
                self.events.put(("cancel","Değişiklik yapılmadı. "+str(exc)))
            finally:
                db.close()
        Thread(target=task,daemon=True).start()

    def process_event(self):
        while not self.events.empty():
            event,value=self.events.get_nowait()
            if event=="step":
                self.bar["value"]=value[0]
                self.progress.set(value[1])
                continue
            self.busy=False
            self.refresh()
            if event=="draft":
                self.editor(*value)
            elif event=="error":
                messagebox.showerror("Yerel öğretmen",value)
            else:
                self.progress.set(value)
                self.loaded=None
                self.sync_model()
                self.bar["value"]=100 if event=="done" else 0
                self.status.configure(text=value.splitlines()[0][:80])

    def enter(self,event):
        if not event.state & 1:
            self.send()
            return "break"

    def send(self):
        question=self.entry.get("1.0","end").strip()
        if not question or self.busy:
            return
        cid=self.current
        self.lib.add(cid,"user",question)
        saved=self.school.recall(question)
        if saved and self.mode.get()=="KedyAI · Deneysel":
            self.lib.add(cid,"assistant",saved)
            self.entry.delete("1.0","end")
            self.refresh()
            self.status.configure(text="Onayladığın yanıttan getirildi")
            return
        history=self.lib.history(cid)
        hits=self.lib.search(cid,question)
        title=self.mode.get()
        mode=self.models[title]
        self.entry.delete("1.0","end")
        self.busy=True
        self.refresh()

        def run():
            try:
                engine=mode
                if isinstance(mode,Path):
                    if not self.loaded or self.loaded[0]!=mode:
                        import torch
                        from kedyai.chat import load_model_and_tokenizer
                        torch.set_num_threads(min(4,os.cpu_count() or 1))
                        self.loaded=(mode,load_model_and_tokenizer(mode,mode.with_name("tokenizer.json"),torch.device("cpu")))
                    engine=self.loaded[1]
                options={"model":title.split(" · ",1)[1]} if mode=="ollama" else self.examples
                result=answer(engine,history,hits,options)
                if hits and isinstance(mode,Path):
                    result+="\n\nİlgili bölüm\n"+hits[0][2]
            except Exception as exc:
                result="Yanıt hazırlanamadı. "+str(exc)
            self.queue.put((cid,result))
        Thread(target=run,daemon=True).start()

    def poll(self):
        self.process_event()
        try:
            cid,result=self.queue.get_nowait()
            self.lib.add(cid,"assistant",result)
            self.busy=False
            self.refresh()
        except Empty:
            pass
        self.root.after(80,self.poll)


if __name__=="__main__":
    import multiprocessing
    multiprocessing.freeze_support()
    import ctypes
    if os.name=="nt":
        ctypes.windll.user32.SetProcessDPIAware()
    root=tk.Tk()
    if "--self-test" in sys.argv:
        import tempfile
        import time
        root.withdraw()
        with tempfile.TemporaryDirectory() as tmp:
            app=Desktop(root,Path(tmp))
            app.lib.index(app.current,"deneme.txt","Deneme belgesindeki renk mavidir.")
            for mode,q in [("Yerel arama","renk"),("KedyAI · Deneysel","Merhaba")]:
                app.choose(mode)
                app.entry.insert("1.0",q)
                app.send()
                start=time.monotonic()
                while app.busy and time.monotonic()-start<120:
                    root.update()
                    time.sleep(.04)
                reply=app.lib.history(app.current)[-1]
                assert reply[0]=="assistant" and not reply[1].startswith("Yanıt hazırlanamadı"),reply
                if mode=="Yerel arama":
                    assert "mavidir" in reply[1]
            app.panel_open()
            app.studio.withdraw()
            app.school.rate(app.current,"Bir hafta kaç gün?","Yedi gün.",True)
            app.start(True)
            start=time.monotonic()
            while app.busy and time.monotonic()-start<180:
                root.update()
                time.sleep(.04)
            assert app.bar["value"]==100,app.progress.get()
            app.school.revert()
            assert app.school.active()=="base"
            app.lib.db.close()
            root.destroy()
    else:
        Desktop(root,HOME)
        root.mainloop()
