import io
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Assignment Problem Solver", page_icon="🎯", layout="wide")
st.title("🎯 Assignment Problem Solver")
st.caption("Balanced and unbalanced assignment models · Hungarian method · Interactive analytics")

def hungarian(cost):
    """O(n^3) shortest-augmenting-path implementation of the Hungarian algorithm."""
    a = np.asarray(cost, dtype=float)
    if a.ndim != 2 or a.shape[0] != a.shape[1] or not np.isfinite(a).all():
        raise ValueError("Solver requires a square matrix containing finite numbers.")
    n = len(a)
    u, v = np.zeros(n+1), np.zeros(n+1)
    p, way = np.zeros(n+1, dtype=int), np.zeros(n+1, dtype=int)
    stages = []
    for i in range(1, n+1):
        p[0] = i
        j0 = 0
        minv = np.full(n+1, np.inf)
        used = np.zeros(n+1, dtype=bool)
        while True:
            used[j0] = True
            i0, delta, j1 = p[j0], np.inf, 0
            for j in range(1, n+1):
                if not used[j]:
                    cur = a[i0-1, j-1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j], way[j] = cur, j0
                    if minv[j] < delta:
                        delta, j1 = minv[j], j
            for j in range(n+1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
        stages.append([(int(p[j]-1), j-1) for j in range(1,n+1) if p[j]])
    pairs = sorted((int(p[j]-1), j-1) for j in range(1,n+1))
    return pairs, float(sum(a[r,c] for r,c in pairs)), stages

with st.sidebar:
    st.header("Model configuration")
    m = st.number_input("Number of jobs", 1, 15, 4)
    n = st.number_input("Number of tasks", 1, 15, 4)
    symbol = st.selectbox("Cost unit", ["₹", "$", "€", "£", "None"])
    symbol = "" if symbol == "None" else symbol
    seed = st.number_input("Example seed", 0, 99999, 12)
    regenerate = st.button("Generate example costs", use_container_width=True)

shape = (int(m), int(n))
if "matrix" not in st.session_state or st.session_state.get("shape") != shape or regenerate:
    rng = np.random.default_rng(int(seed))
    old = st.session_state.get("matrix")
    a = rng.integers(10, 100, shape).astype(float)
    if old is not None and not regenerate:
        old = np.asarray(old)
        a[:min(m,old.shape[0]), :min(n,old.shape[1])] = old[:min(m,old.shape[0]), :min(n,old.shape[1])]
    st.session_state.matrix, st.session_state.shape = a, shape

def labels(key, count, prefix):
    old = st.session_state.get(key, [])
    vals = []
    for i in range(count):
        default = old[i] if i < len(old) else f"{prefix} {i+1}"
        vals.append(st.text_input(f"{prefix} {i+1}", default, key=f"{key}_{i}"))
    st.session_state[key] = vals
    return vals

st.subheader("1 · Name the jobs and tasks")
left, right = st.columns(2)
with left:
    jobs = labels("jobs", int(m), "Job")
with right:
    tasks = labels("tasks", int(n), "Task")

st.subheader("2 · Enter the cost matrix")
st.write("Enter cost, time, distance, or penalty. The objective is to minimize the total selected cost.")
edited = st.data_editor(pd.DataFrame(st.session_state.matrix, index=jobs, columns=tasks),
    use_container_width=True, key="cost_grid",
    column_config={c: st.column_config.NumberColumn(c, step=1.0, format="%.2f") for c in tasks})
try:
    costs = edited.to_numpy(dtype=float)
except (ValueError, TypeError):
    st.error("Every cell must contain a number."); st.stop()
if costs.shape != shape or not np.isfinite(costs).all():
    st.error("All matrix cells must be finite numeric values."); st.stop()

N = max(m,n)
square = np.zeros((N,N), dtype=float)
square[:m,:n] = costs
row_names = jobs + [f"Dummy job {i+1}" for i in range(N-m)]
col_names = tasks + [f"Dummy task {j+1}" for j in range(N-n)]

with st.expander("How unbalanced problems are converted"):
    st.markdown(f"""The original matrix is **{m} × {n}** and is padded to **{N} × {N}**.
    - If jobs outnumber tasks, {N-n} dummy task column(s) are added.
    - If tasks outnumber jobs, {N-m} dummy job row(s) are added.
    - Dummy matches have zero cost. A job matched to a dummy task is left unassigned; a task matched to a dummy job remains unfilled.

    Zero dummy cost means non-assignment carries no penalty. For an application where idleness or outsourcing has a penalty, configure corresponding dummy costs rather than using zero.""")

if st.button("🚀 Solve with Hungarian method", type="primary", use_container_width=True):
    pairs, total, stages = hungarian(square)
    real = [(r,c) for r,c in pairs if r < m and c < n]
    unassigned = [r for r,c in pairs if r < m and c >= n]
    unfilled = [c for r,c in pairs if r >= m and c < n]
    records = [{"Job":jobs[r], "Task":tasks[c], "Cost":costs[r,c], "Status":"Assigned"} for r,c in real]
    records += [{"Job":jobs[r], "Task":"— unassigned", "Cost":0, "Status":"Dummy task"} for r in unassigned]
    records += [{"Job":"— unfilled", "Task":tasks[c], "Cost":0, "Status":"Dummy job"} for c in unfilled]
    st.session_state.result = dict(shape=shape, costs=costs.copy(), jobs=jobs.copy(), tasks=tasks.copy(),
        pairs=pairs, real=real, total=float(sum(costs[r,c] for r,c in real)),
        unassigned=unassigned, unfilled=unfilled, stages=stages, records=records, square=square.copy())

if "result" not in st.session_state:
    st.info("Enter the costs and click Solve to view the optimal assignment."); st.stop()
R = st.session_state.result
if R["shape"] != shape or R["jobs"] != jobs or R["tasks"] != tasks or not np.array_equal(R["costs"], costs):
    st.warning("Inputs have changed. Click Solve again to refresh the result."); st.stop()

st.success("Optimal matching calculated.")
a,b,c,d = st.columns(4)
a.metric("Minimum total cost", f"{symbol}{R['total']:,.2f}")
b.metric("Real assignments", len(R["real"]))
c.metric("Unassigned jobs", len(R["unassigned"]))
d.metric("Unfilled tasks", len(R["unfilled"]))

st.subheader("3 · Optimal assignment")
result = pd.DataFrame(R["records"])
st.dataframe(result, hide_index=True, use_container_width=True)
for r,c in R["real"]:
    st.write(f"**{jobs[r]} → {tasks[c]}** · {symbol}{costs[r,c]:,.2f}")
for r in R["unassigned"]:
    st.write(f"**{jobs[r]}** is not assigned to a real task.")
for c in R["unfilled"]:
    st.write(f"**{tasks[c]}** remains unfilled.")

st.subheader("4 · Visual analytics")
t1,t2,t3,t4,t5 = st.tabs(["Cost heatmaps","Assignment map","Cost breakdown","Benchmarks","Algorithm stages"])
with t1:
    st.plotly_chart(px.imshow(costs, x=tasks, y=jobs, text_auto=".2f", aspect="auto",
        color_continuous_scale="Blues", title="Original cost matrix"), use_container_width=True)
    rowred = square - square.min(axis=1, keepdims=True)
    bothred = rowred - rowred.min(axis=0, keepdims=True)
    x,y = st.columns(2)
    with x:
        st.plotly_chart(px.imshow(rowred, x=col_names, y=row_names, text_auto=".1f",
            title="Row-reduced padded matrix", color_continuous_scale="Teal"), use_container_width=True)
    with y:
        st.plotly_chart(px.imshow(bothred, x=col_names, y=row_names, text_auto=".1f",
            title="Row and column reduced matrix", color_continuous_scale="Teal"), use_container_width=True)
with t2:
    grid = np.zeros((N,N), dtype=int)
    for r,c in R["pairs"]: grid[r,c] = 1
    st.plotly_chart(px.imshow(grid, x=col_names, y=row_names, text_auto=True,
        color_continuous_scale=[[0,"#edf1f5"],[1,"#159b79"]], title="Selected matching (1 = selected)"),
        use_container_width=True)
    st.caption("Dummy rows and columns make the unmatched entities visible.")
with t3:
    if R["real"]:
        detail = pd.DataFrame([{"Job":jobs[r],"Task":tasks[c],"Cost":costs[r,c]} for r,c in R["real"]])
        x,y = st.columns(2)
        with x:
            st.plotly_chart(px.bar(detail, x="Job", y="Cost", color="Task", text_auto=".2f",
                title="Selected cost by job"), use_container_width=True)
        with y:
            if (detail["Cost"] >= 0).all() and detail["Cost"].sum() > 0:
                st.plotly_chart(px.pie(detail, names="Job", values="Cost", title="Cost share by job"), use_container_width=True)
            else:
                st.info("Cost-share pie chart is omitted when selected costs include negative values or sum to zero.")
        st.plotly_chart(px.bar(detail, x="Task", y="Cost", color="Job", text_auto=".2f",
            title="Selected cost by task"), use_container_width=True)
    else:
        st.info("There are no real assignments in this model.")
with t4:
    benchmarks = pd.DataFrame([
        {"Measure":"Hungarian optimum","Total":R["total"],"Feasibility":"One-to-one feasible"},
        {"Measure":"Independent row minima","Total":float(costs.min(axis=1).sum()),"Feasibility":"May repeat tasks"},
        {"Measure":"Independent column minima","Total":float(costs.min(axis=0).sum()),"Feasibility":"May repeat jobs"},
    ])
    st.dataframe(benchmarks, hide_index=True, use_container_width=True)
    st.plotly_chart(px.bar(benchmarks, x="Measure", y="Total", color="Measure", text_auto=".2f",
        title="Optimum vs independent-minimum benchmarks"), use_container_width=True)
    st.caption("Independent minima are reference values only, not necessarily valid assignments.")
with t5:
    st.markdown("**Hungarian method outline**")
    st.markdown("1. Pad a rectangular matrix to square using dummy rows or columns.  2. Reduce rows and columns to expose zero opportunities.  3. Find independent zero matches.  4. If incomplete, update dual potentials and augment the matching.  5. Stop when every padded row and column is matched.")
    st.metric("Augmentation stages", len(R["stages"]))
    st.dataframe(pd.DataFrame([{"Stage":i+1,"Matched cells":len(stage),
        "Current matching":"; ".join(f"{row_names[r]} → {col_names[c]}" for r,c in stage)}
        for i,stage in enumerate(R["stages"])]), hide_index=True, use_container_width=True)
    st.info("The solver uses the shortest-augmenting-path form of the Hungarian algorithm (O(n³)). The reduction matrices are provided as a teaching visualization.")

st.subheader("5 · Export")
out = pd.DataFrame(R["records"])
csv = out.to_csv(index=False).encode("utf-8-sig")
buf = io.BytesIO()
with pd.ExcelWriter(buf, engine="openpyxl") as writer:
    out.to_excel(writer, sheet_name="Assignment", index=False)
    pd.DataFrame([{"Jobs":m,"Tasks":n,"Padded size":N,"Minimum cost":R["total"],
        "Unassigned jobs":len(R["unassigned"]),"Unfilled tasks":len(R["unfilled"]),
        "Algorithm":"Hungarian method"}]).to_excel(writer, sheet_name="Summary", index=False)
x,y = st.columns(2)
x.download_button("⬇ Download CSV", csv, "assignment_result.csv", "text/csv", use_container_width=True)
y.download_button("⬇ Download Excel", buf.getvalue(), "assignment_analysis.xlsx",
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", use_container_width=True)

with st.expander("Mathematical model and assumptions"):
    st.latex(r"\min Z=\sum_{i=1}^{m}\sum_{j=1}^{n}c_{ij}x_{ij}")
    st.latex(r"\sum_j x_{ij}\leq 1,\quad \sum_i x_{ij}\leq 1,\quad x_{ij}\in\{0,1\}")
    st.write("Single-objective minimization, one-to-one matching, finite numeric costs, and zero-cost dummy assignments by default. Prohibited pairings, capacities, and non-assignment penalties are not currently modelled.")
