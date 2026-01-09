import os
import json
import pandas as pd
from fastapi import FastAPI, Body, HTTPException
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_core.tools import tool
from langchain_core.messages import SystemMessage, HumanMessage, ToolMessage

load_dotenv()

DATA_DIR = "Data"
STATS_PATH = os.path.join(DATA_DIR, "subbasin_stats_2022.csv")
CLASS_AREA_PATH = os.path.join(DATA_DIR, "subbasin_class_area_2022.csv")
KNOWLEDGE_PATH = os.path.join(DATA_DIR, "llm_knowledge_pack_2022.csv")

if not os.path.exists(STATS_PATH):
    raise FileNotFoundError(f"Missing: {STATS_PATH}")
if not os.path.exists(CLASS_AREA_PATH):
    raise FileNotFoundError(f"Missing: {CLASS_AREA_PATH}")
if not os.path.exists(KNOWLEDGE_PATH):
    raise FileNotFoundError(f"Missing: {KNOWLEDGE_PATH}")

STATS = pd.read_csv(STATS_PATH)
CLASS_AREA = pd.read_csv(CLASS_AREA_PATH)
KNOWLEDGE = pd.read_csv(KNOWLEDGE_PATH).iloc[0].to_dict()

# Normalize subbasin_id
if "subbasin_id" not in STATS.columns and "HYBAS_ID" in STATS.columns:
    STATS["subbasin_id"] = STATS["HYBAS_ID"].astype(str)
elif "subbasin_id" in STATS.columns:
    STATS["subbasin_id"] = STATS["subbasin_id"].astype(str)

if "subbasin_id" not in CLASS_AREA.columns and "HYBAS_ID" in CLASS_AREA.columns:
    CLASS_AREA["subbasin_id"] = CLASS_AREA["HYBAS_ID"].astype(str)
elif "subbasin_id" in CLASS_AREA.columns:
    CLASS_AREA["subbasin_id"] = CLASS_AREA["subbasin_id"].astype(str)

app = FastAPI(title="RUSLE GeoAI Copilot")


def fmt(x, nd=2):
    try:
        return round(float(x), nd)
    except Exception:
        return x


@app.get("/health")
def health():
    return {
        "ok": True,
        "rows_stats": int(len(STATS)),
        "rows_class_area": int(len(CLASS_AREA)),
        "groq_model": os.getenv("GROQ_MODEL", ""),
    }


# -----------------------------
# Tools as plain endpoints
# -----------------------------
@app.post("/tools/rank_subbasins")
def rank_subbasins(payload: dict = Body(...)):
    metric = payload.get("metric", "A")
    agg = payload.get("agg", "mean")
    top_k = int(payload.get("top_k", 10))
    descending = bool(payload.get("descending", True))

    col = f"{metric}_{agg}"
    if col not in STATS.columns:
        raise HTTPException(status_code=400, detail=f"Column not found: {col}")

    out = STATS[["subbasin_id", col]].copy()
    out = out.sort_values(col, ascending=not descending).head(max(1, min(top_k, 200)))

    # Round the metric values
    rows = [{"subbasin_id": r["subbasin_id"], col: fmt(r[col], 2)} for _, r in out.iterrows()]
    return {"column": col, "rows": rows}


@app.post("/tools/drivers_of_subbasin")
def drivers_of_subbasin(payload: dict = Body(...)):
    sub_id = str(payload.get("subbasin_id", "")).strip()
    agg = payload.get("agg", "mean")

    if not sub_id:
        raise HTTPException(status_code=400, detail="subbasin_id is required")

    row = STATS[STATS["subbasin_id"] == sub_id]
    if row.empty:
        raise HTTPException(status_code=404, detail=f"subbasin_id not found: {sub_id}")

    row = row.iloc[0]
    factors = ["R", "K", "LS", "C", "P"]
    deltas = []

    for f in factors:
        c = f"{f}_{agg}"
        if c in STATS.columns:
            basin_mean = float(pd.to_numeric(STATS[c], errors="coerce").mean())
            sub_val = float(row[c])
            deltas.append({
                "factor": f,
                "subbasin": fmt(sub_val, 2),
                "basin_mean": fmt(basin_mean, 2),
                "delta": fmt(sub_val - basin_mean, 2)
            })

    deltas = sorted(deltas, key=lambda x: abs(x["delta"]), reverse=True)

    return {
        "subbasin_id": sub_id,
        "agg": agg,
        "top_drivers": deltas[:3],
        "all_factors": deltas
    }


@app.get("/tools/area_by_class")
def area_by_class():
    class_cols = [c for c in ["1", "2", "3", "4", "5"] if c in CLASS_AREA.columns]
    if not class_cols:
        raise HTTPException(status_code=400, detail="Class columns 1..5 not found in class_area CSV")

    totals = {c: fmt(pd.to_numeric(CLASS_AREA[c], errors="coerce").fillna(0).sum(), 2) for c in class_cols}
    return {"units": "km2", "totals": totals}


@app.get("/tools/hotspot_summary")
def hotspot_summary():
    if "A_mean" in STATS.columns:
        a = pd.to_numeric(STATS["A_mean"], errors="coerce").dropna()
        return {
            "hotspot_rule": "hotspot pixels defined as A > 40 in raster",
            "A_mean_p90": fmt(a.quantile(0.9), 2),
            "A_mean_max": fmt(a.max(), 2),
            "note": "For hotspot area, compute raster area in GIS or add a raster-area tool later."
        }
    return {"note": "A_mean not found in stats; cannot summarize"}


@app.get("/tools/qa_checks")
def qa_checks():
    checks = []
    for col in ["A_mean", "R_mean", "LS_mean", "C_mean", "P_mean"]:
        if col in STATS.columns:
            miss = float(pd.to_numeric(STATS[col], errors="coerce").isna().mean())
            if miss > 0.05:
                checks.append({"issue": "missing_values", "column": col, "missing_fraction": fmt(miss, 3)})

    if "C_mean" in STATS.columns:
        cmin = float(pd.to_numeric(STATS["C_mean"], errors="coerce").min())
        cmax = float(pd.to_numeric(STATS["C_mean"], errors="coerce").max())
        if cmin < -0.05 or cmax > 1.05:
            checks.append({"issue": "c_out_of_range", "min": fmt(cmin, 3), "max": fmt(cmax, 3)})

    return {"issues": checks}


# -----------------------------
# LangChain tools (same logic)
# -----------------------------
@tool
def tool_rank_subbasins(metric: str = "A", agg: str = "mean", top_k: int = 10, descending: bool = True) -> str:
    """Rank subbasins by a metric like A_mean, LS_mean, etc. Returns JSON."""
    col = f"{metric}_{agg}"
    if col not in STATS.columns:
        return json.dumps({"error": f"Column not found: {col}"})

    out = STATS[["subbasin_id", col]].copy()
    out = out.sort_values(col, ascending=not descending).head(max(1, min(int(top_k), 50)))

    records = [{"subbasin_id": r["subbasin_id"], col: fmt(r[col], 2)} for _, r in out.iterrows()]
    return json.dumps(records, ensure_ascii=False)


@tool
def tool_drivers_of_subbasin(subbasin_id: str, agg: str = "mean") -> str:
    """Explain drivers for one subbasin by comparing factor means vs basin means. Returns JSON."""
    sub_id = str(subbasin_id).strip()
    row = STATS[STATS["subbasin_id"] == sub_id]
    if row.empty:
        return json.dumps({"error": f"subbasin_id not found: {sub_id}"})

    row = row.iloc[0]
    factors = ["R", "K", "LS", "C", "P"]
    out = []

    for f in factors:
        c = f"{f}_{agg}"
        if c in STATS.columns:
            basin_mean = float(pd.to_numeric(STATS[c], errors="coerce").mean())
            sub_val = float(row[c])
            out.append({
                "factor": f,
                "subbasin": fmt(sub_val, 2),
                "basin_mean": fmt(basin_mean, 2),
                "delta": fmt(sub_val - basin_mean, 2)
            })

    out = sorted(out, key=lambda x: abs(x["delta"]), reverse=True)
    return json.dumps({"subbasin_id": sub_id, "agg": agg, "factors": out}, ensure_ascii=False)


@tool
def tool_area_by_class() -> str:
    """Total area by erosion class (1..5) in km2 across all subbasins. Returns JSON."""
    class_cols = [c for c in ["1", "2", "3", "4", "5"] if c in CLASS_AREA.columns]
    if not class_cols:
        return json.dumps({"error": "Class columns 1..5 not found"})

    totals = {c: fmt(pd.to_numeric(CLASS_AREA[c], errors="coerce").fillna(0).sum(), 2) for c in class_cols}
    return json.dumps({"units": "km2", "totals": totals}, ensure_ascii=False)


@tool
def tool_qa_checks() -> str:
    """Basic QA checks on zonal stats: missing values, C range. Returns JSON."""
    return json.dumps(qa_checks(), ensure_ascii=False)


# -----------------------------
# LLM Copilot endpoint
# -----------------------------
@app.post("/chat")
def chat(question: str = Body(..., embed=True)):
    groq_key = os.getenv("GROQ_API_KEY", "").strip()
    if not groq_key:
        raise HTTPException(status_code=500, detail="GROQ_API_KEY missing. Put it in .env")

    model_name = os.getenv("GROQ_MODEL", "llama-3.1-70b-versatile")

    llm = ChatGroq(
        api_key=groq_key,
        model=model_name,
        temperature=0.2,
    )

    system = f"""
You are a geospatial soil erosion copilot.
The erosion model is RUSLE: A = R*K*LS*C*P.
Use tools when you need rankings or numbers.
Return answers in a clean readable format.

Context:
{KNOWLEDGE}
""".strip()

    tools = [tool_rank_subbasins, tool_drivers_of_subbasin, tool_area_by_class, tool_qa_checks]
    bound = llm.bind_tools(tools)

    messages = [
        SystemMessage(content=system),
        HumanMessage(content=question),
    ]

    tool_map = {
        "tool_rank_subbasins": tool_rank_subbasins,
        "tool_drivers_of_subbasin": tool_drivers_of_subbasin,
        "tool_area_by_class": tool_area_by_class,
        "tool_qa_checks": tool_qa_checks,
    }

    for _ in range(6):
        resp = bound.invoke(messages)
        messages.append(resp)

        tool_calls = getattr(resp, "tool_calls", None) or []
        if not tool_calls:
            clean = (resp.content or "").replace("\\n", "\n").strip()
            return {"model": model_name, "question": question, "answer_text": clean}

        for tc in tool_calls:
            name = tc.get("name")
            args = tc.get("args", {}) or {}
            call_id = tc.get("id")

            if name not in tool_map:
                tool_result = json.dumps({"error": f"Unknown tool: {name}"})
            else:
                tool_result = tool_map[name].invoke(args)

            messages.append(ToolMessage(content=tool_result, tool_call_id=call_id or f"call_{name}"))

    return {"model": model_name, "question": question, "answer_text": "Tool loop reached max steps. Try a narrower question."}


# -----------------------------
# Pretty endpoint for UI/demo
# -----------------------------
@app.post("/chat_pretty")
def chat_pretty(question: str = Body(..., embed=True)):
    out = chat(question)
    text = out.get("answer_text", "")
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    return {"model": out.get("model", ""), "question": out.get("question", ""), "answer": lines}
