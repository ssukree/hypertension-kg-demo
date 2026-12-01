# Hypertension Knowledge Graph Demo (KG + LLM, Neuro-symbolic)

สื่อการสอนวิชา Digital Health: การใช้ **Knowledge Graph (KG)** ร่วมกับ **LLM**
หัวข้อ: การเลือกยาลดความดันโลหิตตามโรคร่วม (compelling indications, contraindications, ผลข้างเคียง, เป้าหมาย BP)

> ⚠️ **เพื่อการศึกษาเท่านั้น ห้ามใช้ประกอบการตัดสินใจทางคลินิก**
> KG นี้สร้างโดย AI agent จากการอ่านเอกสารบนอินเทอร์เน็ต อาจไม่ครบถ้วนหรือผิดพลาดได้

## ไฟล์

| ไฟล์ | คำอธิบาย |
|---|---|
| `kg.json` | Knowledge graph: 149 nodes, 397 edges, 22 sources |
| `kg.html` | ตัวแสดงกราฟแบบ interactive (ดาวน์โหลดแล้วเปิดในเบราว์เซอร์) |
| `colab_neurosymbolic_demo.py` | โค้ด demo วิธี neuro-symbolic สำหรับวางใน Google Colab ทีละ cell |

## โครงสร้าง KG (`kg.json`)

- **nodes**: `Condition`, `DrugClass`, `Drug`, `AdverseEffect`, `Outcome`, `Target`, `Procedure`
  - ศัพท์ normalize ด้วยรหัสมาตรฐาน: **ATC** (ยา), **ICD-10** (WHO 2019) และ **SNOMED CT** (International)
  - มี `label_th` และ `synonyms` (ไทย/อังกฤษ/ตัวย่อ) ไว้ map คำถามภาษาธรรมชาติ
- **edges**: relation เช่น `FIRST_LINE_FOR`, `INDICATED_FOR`, `CONTRAINDICATED_IN`, `USE_WITH_CAUTION_IN`, `CAUSES`, `BP_TARGET`, `REDUCES_RISK_OF`, `MEMBER_OF`
  - ทุก edge มี `sources`, `source_location`, `evidence_quote`, ระดับ COR/LOE (ถ้ามี) และ `evidence_basis`
  - edge ที่มาจากความรู้พื้นฐานของโมเดล (ไม่ได้อ่านจากเอกสาร) ติดป้าย `background_knowledge` (34 edges)
- เมื่อ guideline เห็นต่างกัน (เช่น ESC 2024 vs AHA 2025 vs แนวทางไทย 2567) จะแยกเป็น edge คนละเส้น แต่ละเส้นอ้างแหล่งของตัวเอง

## แหล่งความรู้

- **Guideline:** ESC 2024 (อ่านฉบับเต็ม), แนวทางการรักษาโรคความดันโลหิตสูงในเวชปฏิบัติทั่วไป พ.ศ. 2567 สมาคมความดันโลหิตสูงแห่งประเทศไทย (อ่านฉบับเต็ม), KDIGO 2021 BP in CKD (อ่านฉบับเต็ม), AHA/ACC 2025 (อ่านเฉพาะบทสรุปจากแหล่งรอง)
- **RCT / meta-analysis (อ่านเฉพาะ abstract):** SPRINT, STEP, ESPRIT, PATHWAY-2, ONTARGET, ALLHAT, ACCOMPLISH, CREDENCE, DAPA-CKD, EMPA-KIDNEY, FIDELIO-DKD, FIGARO-DKD, PARADIGM-HF, CHAP, BPLTTC 2021

รายละเอียดของแต่ละแหล่ง (DOI/PMID/URL) อยู่ใน `kg.json` → `sources`

## Demo ใน Google Colab

1. ใส่ `GROQ_API_KEY` ใน Colab **Secrets** (ไอคอนกุญแจทางซ้าย) แล้วเปิด Notebook access (สมัคร key ฟรีได้ที่ console.groq.com)
2. copy แต่ละ cell (`# %% ...`) จาก `colab_neurosymbolic_demo.py` ไปวางแล้วรัน

```
คำถามภาษาไทย → LLM (แปลงเป็น JSON เท่านั้น) → grounding เข้า node ใน KG → กฎ symbolic → คำตอบ + edge id + แหล่งอ้างอิง
```

ถ้าจะโหลดเฉพาะ KG:

```python
import requests
kg = requests.get("https://raw.githubusercontent.com/ssukree/hypertension-kg-demo/main/kg.json").json()
```
