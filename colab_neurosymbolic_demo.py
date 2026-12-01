# =====================================================================
# Neuro-symbolic demo: LLM แปลงภาษาอย่างเดียว + Symbolic reasoning บน Knowledge Graph
# หัวข้อ: การเลือกยาลดความดันโลหิตตามโรคร่วม (kg.json สร้างโดย Agent 1 จาก ESC 2024 / AHA 2025 / THS 2024 / KDIGO 2021)
#
# Pipeline:  คำถามภาษาไทย --(LLM: neural)--> JSON {intent, drugs, conditions}
#            --(grounding: symbolic)--> node id ใน KG
#            --(rules: symbolic)--> คำตัดสิน + เส้นทางหลักฐาน
#            --(template: symbolic)--> คำตอบภาษาไทยพร้อมแหล่งอ้างอิง  (ไม่มี LLM ในขั้นตอนตัดสิน)
#
# วิธีใช้ใน Colab: copy แต่ละ cell (# %% ...) ไปวางทีละ cell
# ก่อนรัน: ใส่ GROQ_API_KEY ใน Colab Secrets (ไอคอนกุญแจทางซ้าย) และเปิด "Notebook access"
# =====================================================================

# %% [Cell 1] ตั้งค่า + โหลด Knowledge Graph
import json, re, difflib, unicodedata, requests
from collections import defaultdict

KG_URL = "https://raw.githubusercontent.com/ssukree/hypertension-kg-demo/main/kg.json"
MODEL = "openai/gpt-oss-20b"          # ลองเปลี่ยนเป็น "qwen/qwen3.8-27b" หรือ "openai/gpt-oss-120b" เพื่อเทียบ

try:
    from google.colab import userdata
    GROQ_API_KEY = userdata.get("GROQ_API_KEY")
except ImportError:                     # รันนอก Colab: อ่านจาก environment variable
    import os
    GROQ_API_KEY = os.environ.get("GROQ_API_KEY")

KG = requests.get(KG_URL, timeout=30).json()
NODES = {n["id"]: n for n in KG["nodes"]}
SOURCES = {s["id"]: s for s in KG["sources"]}
OUT, INC = defaultdict(list), defaultdict(list)
for e in KG["edges"]:
    OUT[e["source"]].append(e)
    INC[e["target"]].append(e)
print(f"โหลด KG แล้ว: {len(NODES)} nodes, {len(KG['edges'])} edges, {len(SOURCES)} sources")


# %% [Cell 2] NEURAL: ให้ LLM แปลงคำถามเป็นโครงสร้างเท่านั้น (ไม่ให้ตอบคำถาม)
PARSER_PROMPT = """You are a semantic parser for a hypertension drug knowledge graph.
Do NOT answer the question. Only convert it into JSON with these keys:
- "intent": exactly ONE of
    "check"           : asks whether a specific drug/drug class can be used in a patient/condition
    "drugs_for"       : asks which drugs to use / avoid for a patient or condition(s)
    "adverse_effects" : asks about side effects of a drug/drug class
    "bp_target"       : asks about the blood-pressure goal for a patient/condition
- "drugs": list of drug or drug-class names mentioned, in English generic form (e.g. "enalapril", "ACE inhibitor"). [] if none.
- "conditions": list of EVERY patient condition/population mentioned, each as a short separate English term
   (e.g. "pregnancy", "type 2 diabetes", "chronic kidney disease with albuminuria", "gout", "older adults"). [] if none.
   If the patient has hypertension and nothing else is specified, include "hypertension".
Return JSON only."""

def parse(question):
    r = requests.post(
        "https://api.groq.com/openai/v1/chat/completions",
        headers={"Authorization": f"Bearer {GROQ_API_KEY}"},
        json={"model": MODEL, "temperature": 0,
              "response_format": {"type": "json_object"},
              "messages": [{"role": "system", "content": PARSER_PROMPT},
                           {"role": "user", "content": question}]},
        timeout=60)
    r.raise_for_status()
    return json.loads(r.json()["choices"][0]["message"]["content"])


# %% [Cell 3] SYMBOLIC grounding: map คำที่ LLM ให้มา -> node id ที่มีอยู่จริงใน KG (ผ่าน synonyms)
def norm(s):
    s = unicodedata.normalize("NFKC", str(s)).lower()
    s = re.sub(r"[-_/().,'\"]", " ", s)
    return " ".join(s.split())

def node_terms(n):
    return [n["label"], n.get("label_th", ""), n["id"].split(":")[-1].replace("_", " ")] + n.get("synonyms", [])

def ground(term, allowed_types):
    """คืน (node_id, score) ที่ดีที่สุด หรือ (None, score) ถ้าไม่มั่นใจ -> ระบบจะไม่เดา"""
    q, best = norm(term), (None, 0.0)
    for nid, n in NODES.items():
        if n["type"] not in allowed_types:
            continue
        for t in map(norm, node_terms(n)):
            if not t:
                continue
            s = 1.0 if t == q else difflib.SequenceMatcher(None, q, t).ratio()
            if s > best[1]:
                best = (nid, s)
    return best if best[1] >= 0.80 else (None, best[1])

def classes_of(drug_id):
    return [e["target"] for e in OUT[drug_id] if e["relation"] == "MEMBER_OF"]

def members(class_id):
    return [e["source"] for e in INC[class_id] if e["relation"] == "MEMBER_OF"]


# %% [Cell 4] SYMBOLIC reasoning: กฎที่เขียนชัดเจน ตรวจสอบได้ ได้ผลเดิมทุกครั้ง
POSITIVE = ("FIRST_LINE_FOR", "INDICATED_FOR", "ADD_ON_FOR")
CAUTION = ("USE_WITH_CAUTION_IN", "WORSENS")
NEGATIVE = ("CONTRAINDICATED_IN",)

def edges_between(subjects, cond):
    return [e for s in subjects for e in OUT[s] if e["target"] == cond]

def verdict_of(edges):
    rels = {e["relation"] for e in edges}
    if rels & set(NEGATIVE): v = "ห้ามใช้"
    elif rels & set(CAUTION): v = "ใช้ด้วยความระมัดระวัง"
    elif rels & set(POSITIVE): v = "แนะนำ / ใช้ได้"
    else: return "ไม่มีข้อมูลใน KG", False
    conflict = bool(rels & set(NEGATIVE + CAUTION)) and bool(rels & set(POSITIVE))
    return v, conflict

def rule_check(drug, conds):
    subjects = [drug] + classes_of(drug)
    results = []
    for c in conds:
        es = edges_between(subjects, c)
        v, conflict = verdict_of(es)
        results.append({"condition": c, "verdict": v, "conflict": conflict, "edges": es})
    # กฎรวม: ถ้าภาวะใดภาวะหนึ่ง "ห้ามใช้" -> ภาพรวมห้ามใช้ (ความปลอดภัยมาก่อน)
    order = ["ห้ามใช้", "ใช้ด้วยความระมัดระวัง", "แนะนำ / ใช้ได้", "ไม่มีข้อมูลใน KG"]
    overall = min((r["verdict"] for r in results), key=order.index) if results else "ไม่มีข้อมูลใน KG"
    return {"subjects": subjects, "per_condition": results, "overall": overall}

GENERAL = "cond:hypertension"   # ภาวะพื้นฐาน: ใช้หาตัวเลือก แต่คำเตือนทั่วไปของมัน (เช่น "ไม่ใช่ยาเริ่มต้น") ไม่ใช้ตัดยา
                                 # ถ้าผู้ป่วยมีภาวะเฉพาะอื่นอยู่แล้ว
DRUGLIKE = ("DrugClass", "Drug")

def rule_drugs_for(conds):
    """กฎหลายภาวะ (multi-morbidity):
       1) ห้ามใช้ในภาวะใดภาวะหนึ่ง -> ตัดออก (ความปลอดภัยมาก่อน)
       2) มีข้อบ่งใช้เฉพาะ (compelling indication) ในภาวะร่วมของผู้ป่วย -> แนะนำ (ถ้ามีข้อควรระวังให้แสดงคู่กัน)
       3) มีแค่ข้อบ่งใช้ทั่วไป + มีข้อควรระวัง -> กลุ่มระวัง
       4) เรียงลำดับตามจำนวนภาวะร่วมที่ยานั้นมีข้อบ่งใช้ (ยิ่งครอบคลุมหลายโรคยิ่งดี)"""
    specific = [c for c in conds if c != GENERAL] or conds
    cands = defaultdict(list)
    for c in conds:
        for e in INC[c]:
            if e["relation"] in POSITIVE and NODES[e["source"]]["type"] in DRUGLIKE:
                cands[e["source"]].append(e)
    recommended, caution, excluded = [], [], []
    for d, pos in cands.items():
        subj = [d] + classes_of(d)
        neg = [e for c in specific for e in edges_between(subj, c) if e["relation"] in NEGATIVE]
        cau = [e for c in specific for e in edges_between(subj, c) if e["relation"] in CAUTION]
        pos_specific = [e for e in pos if e["target"] in specific and e["target"] != GENERAL]
        if neg:
            excluded.append((d, pos, neg))
        elif pos_specific or not cau:
            recommended.append((d, pos, cau))
        else:
            caution.append((d, pos, cau))
    # ห้ามใช้ที่ไม่ได้อยู่ในรายการตัวเลือก (เช่น ACEi ในคนท้อง) ก็ต้องเตือนด้วย
    seen = {x[0] for x in excluded}
    for c in specific:
        for e in INC[c]:
            if e["relation"] in NEGATIVE and NODES[e["source"]]["type"] in DRUGLIKE and e["source"] not in cands:
                if e["source"] in seen:
                    next(x for x in excluded if x[0] == e["source"])[2].append(e)
                else:
                    excluded.append((e["source"], [], [e])); seen.add(e["source"])
    rank = {"FIRST_LINE_FOR": 0, "INDICATED_FOR": 1, "ADD_ON_FOR": 2}
    def key(x):
        covered = {e["target"] for e in x[1] if e["target"] != GENERAL}
        return (-len(covered), min(rank[e["relation"]] for e in x[1]))
    recommended.sort(key=key)
    return {"recommended": recommended, "caution": caution, "excluded": excluded}

def rule_adverse_effects(drug):
    subjects = [drug] + classes_of(drug)
    return [e for s in subjects for e in OUT[s] if e["relation"] == "CAUSES"]

def rule_bp_target(conds):
    return [e for c in conds for e in OUT[c] if e["relation"] == "BP_TARGET"]


# %% [Cell 5] SYMBOLIC verbalization: template ภาษาไทย ทุกประโยคผูกกับ edge id + แหล่งอ้างอิง
def L(nid):
    n = NODES[nid]; return f"{n.get('label_th') or n['label']} ({n['label']})"

def cite(e):
    tags = "/".join(x for x in [e.get("class_of_recommendation"), e.get("level_of_evidence")] if x)
    src = ", ".join(e["sources"])
    bk = " ⚠️background-knowledge" if e.get("evidence_basis") == "background_knowledge" else ""
    return f"[{e['id']} · {src}{' · ' + tags if tags else ''}{bk}]"

def path_str(e):
    return f"{NODES[e['source']]['label']} --{e['relation']}--> {NODES[e['target']]['label']}"

def ask(question, show_json=True):
    print("❓", question)
    parsed = parse(question)                                   # <-- จุดเดียวที่ใช้ LLM
    if show_json: print("🧠 LLM parse:", json.dumps(parsed, ensure_ascii=False))

    drugs, conds, used = [], [], []
    print("🔗 Grounding (symbolic):")
    for t in parsed.get("drugs", []):
        nid, s = ground(t, ("Drug", "DrugClass")); print(f"   ยา  '{t}' -> {nid} ({s:.2f})")
        if nid: drugs.append(nid)
    for t in parsed.get("conditions", []):
        nid, s = ground(t, ("Condition",)); print(f"   ภาวะ '{t}' -> {nid} ({s:.2f})")
        if nid and nid not in conds: conds.append(nid)

    intent = parsed.get("intent")
    print("\n💬 คำตอบ (สร้างจากกฎ ไม่ใช่จาก LLM):")
    if intent == "check" and drugs and conds:
        for d in drugs:
            r = rule_check(d, conds)
            print(f"  ▶ {L(d)}: **{r['overall']}**")
            if len(r["subjects"]) > 1: print(f"     (อยู่ในกลุ่ม {', '.join(NODES[s]['label'] for s in r['subjects'][1:])})")
            for pc in r["per_condition"]:
                flag = "  ⚖️ แหล่งอ้างอิงขัดกัน" if pc["conflict"] else ""
                print(f"   - ใน {L(pc['condition'])}: {pc['verdict']}{flag}")
                for e in pc["edges"]:
                    used.append(e["id"]); print(f"       {path_str(e)} {cite(e)}")
                    if e.get("evidence_quote"): print(f"         “{e['evidence_quote']}”")
    elif intent == "drugs_for" and conds:
        r = rule_drugs_for(conds)
        print(f"  ผู้ป่วยที่มี: {', '.join(L(c) for c in conds)}")
        print("  ✅ แนะนำ (เรียงตามจำนวนภาวะร่วมที่มีข้อบ่งใช้):")
        for d, pos, cau in r["recommended"]:
            used += [e["id"] for e in pos + cau]
            pos = sorted(pos, key=lambda e: e["target"] == GENERAL)          # ข้อบ่งใช้เฉพาะขึ้นก่อน
            print(f"     • {L(d)} — " + "; ".join(f"{e['relation']} {NODES[e['target']]['label']} {cite(e)}" for e in pos[:3]))
            for e in cau[:2]:
                print(f"         ⚠️ แต่ {e['relation']} {NODES[e['target']]['label']} {cite(e)}" + (f" — {e['note']}" if e.get("note") else ""))
        if r["caution"]:
            print("  ⚠️ มีข้อบ่งใช้ แต่ต้องระวังในภาวะอื่นของผู้ป่วย:")
            for d, pos, cau in r["caution"]:
                used += [e["id"] for e in pos + cau]
                print(f"     • {L(d)} — " + "; ".join(f"{e['relation']} {NODES[e['target']]['label']} {cite(e)}" for e in cau[:2]))
        if r["excluded"]:
            print("  ⛔ ห้ามใช้ (แม้บางตัวจะมีข้อบ่งใช้ในอีกภาวะหนึ่ง):")
            for d, pos, neg in r["excluded"]:
                used += [e["id"] for e in neg]
                why = f" (แม้จะ {pos[0]['relation']} {NODES[pos[0]['target']]['label']})" if pos else ""
                print(f"     • {L(d)}{why} — " + "; ".join(f"CONTRAINDICATED_IN {NODES[e['target']]['label']} {cite(e)}" for e in neg[:2]))
    elif intent == "adverse_effects" and drugs:
        for d in drugs:
            es = rule_adverse_effects(d); used += [e["id"] for e in es]
            print(f"  ▶ ผลข้างเคียงของ {L(d)}:")
            for e in es: print(f"     • {L(e['target'])} {cite(e)}")
            if not es: print("     (ไม่มีข้อมูลใน KG)")
    elif intent == "bp_target" and conds:
        es = rule_bp_target(conds); used += [e["id"] for e in es]
        for e in es:
            print(f"  • {NODES[e['source']]['label']}: {NODES[e['target']]['label']} {cite(e)}")
            if e.get("note"): print(f"      note: {e['note']}")
        if not es: print("  (ไม่มีข้อมูลเป้าหมาย BP สำหรับภาวะนี้ใน KG)")
    else:
        print("  ระบบตอบไม่ได้: intent ไม่รองรับ หรือ map คำในคำถามเข้ากับ KG ไม่ได้ -> ไม่เดาคำตอบ")

    srcs = sorted({s for e in KG["edges"] if e["id"] in used for s in e["sources"]})
    if srcs:
        print("\n📚 แหล่งอ้างอิง:")
        for s in srcs: print(f"   {s}: {SOURCES[s]['title']} ({SOURCES[s].get('year', '')})")
    print("-" * 80)


# %% [Cell 6] ทดลองถาม
ask("คนท้องที่เป็นความดันสูง กินยา enalapril ได้ไหมคะ")
ask("ผู้ป่วยเบาหวานที่มีไตเรื้อรังและมีโปรตีนรั่วในปัสสาวะ ควรใช้ยาลดความดันกลุ่มไหน")
ask("คนไข้เป็นเกาต์ ใช้ hydrochlorothiazide ได้ไหม")
ask("ผู้สูงอายุ 80 ปี ควรคุมความดันให้อยู่ที่เท่าไร")


# %% [Cell 7] ลองเปรียบเทียบโมเดล: ขั้นตอน symbolic เหมือนเดิม เปลี่ยนแค่ตัวแปลงภาษา
for m in ["openai/gpt-oss-20b", "qwen/qwen3.8-27b"]:
    MODEL = m
    print(f"\n######## MODEL = {m}")
    ask("หญิงตั้งครรภ์ที่เป็นหอบหืด ควรเลือกยาลดความดันตัวไหน")
