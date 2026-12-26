"""End-to-end check of the demo API on a spare port: python tests/demo_api.py"""
import subprocess,sys,json,time,urllib.request as U,os
R=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); p=subprocess.Popen([sys.executable,R+"/demo/server.py","10","8799"],stdout=subprocess.PIPE); p.stdout.readline()
def J(path,d=None):
    r=U.Request("http://127.0.0.1:8799"+path,None if d is None else json.dumps(d).encode(),{"Content-Type":"application/json"})
    try: return json.load(U.urlopen(r))
    except U.HTTPError as e: return json.load(e)
say=lambda t,u=0: J("/api/say",dict(text=t,user=u,store=True)); res=[]
def ck(n,ok,x=""): res.append(ok); print("PASS" if ok else "FAIL",n,x)
try:
    s=J("/api/state"); ck("learning starts off",s["learn"] is False)
    r=say("bakodu 's cityA is city3"); ck("no weight change while off",r["kind"]=="heard" and r["state"]["n"]==0)
    J("/api/reset",{}); r=say("what is the cityA~ of bakodu ?"); ck("untaught -> not city3",r["weights"]["answer"]!="city3",r["weights"])
    J("/api/learn",dict(on=True)); r=say("bakodu 's cityA is city3"); ck("lesson changes weights",r["kind"]=="learned" and r["change"][1]["norm"]>0,(round(r["before"]["p"],2),round(r["after"]["p"],2)))
    J("/api/reset",{}); r=say("what is the cityA~ of bakodu ?"); ck("recall after reset, new wording",r["weights"]["answer"]=="city3" and r["context"] is None and r["retrieval"] is None,r["weights"])
    say("rule mapeki : plus 3"); say("gifo means drink4"); say("I prefer food2 as foodA",1); J("/api/reset",{})
    ck("table recalls too",say("what is the cityA~ of bakodu ?")["table"]["answer"]=="city3"); ck("table applies rule",say("what is mapeki of 9 ?")["table"]["answer"]=="n2"); ck("rule on unseen input",say("what is mapeki of 9 ?")["weights"]["answer"]=="n2"); ck("vocabulary",say("what does gifo mean ?")["weights"]["answer"]=="drink4"); ck("preference",say("what does user1 prefer for foodA ?")["weights"]["answer"]=="food2")
    J("/api/save",dict(name="selftest")); r=say("no the cityA of bakodu is city7"); a=say("what is the cityA of bakodu ?")["weights"]; ck("own correction",a["answer"]=="city7",a)
    J("/api/undo",{}); ck("undo restores",say("what is the cityA of bakodu ?")["weights"]["answer"]=="city3")
    J("/api/wipe",{}); ck("erase",say("what is the cityA of bakodu ?")["weights"]["answer"]!="city3"); J("/api/load",dict(name="selftest")); ck("reload from disk",say("what is the cityA of bakodu ?")["weights"]["answer"]=="city3")
    ck("table reloads too",say("what is the cityA of bakodu ?")["table"]["answer"]=="city3")
    J("/api/reset",{}); say("bakodu 's cityA is city3",2); say("bakodu 's cityA is city3",3); r=say("bakodu 's cityA is city9",4); ck("table states what it did",r["table"]["action"] in ("accept","reject"),r["table"]["action"])
    old=[c for c in J("/api/state")["checkpoints"] if c!="selftest"]
    if old: ck("checkpoint of another model refused","belongs to model" in J("/api/load",dict(name=old[0])).get("error",""))
    ck("unknown words explained","error" in say("hello there")); ck("frozen model unchanged",J("/api/state")["frozen_ok"])
finally:
    p.terminate(); f=R+"/demo/checkpoints/selftest.pt"; os.path.exists(f) and os.remove(f)
print(f"{sum(res)}/{len(res)} passed"); sys.exit(not all(res))
