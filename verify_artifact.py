"""Verify archived files and numerical values cited in Appendix A.
No Qiskit execution is performed here.
"""
from pathlib import Path
import hashlib, json, math
root=Path(__file__).resolve().parent
results=root/"results"
def load(name):
    return json.loads((results/name).read_text())
def near(a,b):
    assert math.isclose(a,b,abs_tol=1e-9,rel_tol=1e-9),(a,b)
manifest=json.loads((root/"manifest.json").read_text())
for name,expected in manifest.items():
    v=(root/name).read_bytes()
    assert hashlib.sha256(v).hexdigest()==expected,name
print(f"PASS: verified {len(manifest)} archived file hashes")
r=load("valid_A_comparison.json")
assert r["F"]==[4,4,3,3] and r["rho"]==0
for a,b in zip(r["mask_avg_A"],[.5,0,.5,0]):near(a,b)
cases={x["name"]:x for x in r["records"]}
assert [(cases[n]["qubits"],cases[n]["remote_CX"],cases[n]["state_transfers"]) for n in ["Tan","Li","A","B"]]==[(23,4,12),(20,4,12),(10,4,0),(16,4,0)]
print("PASS: Appendix A.1 / Table 6 circuit counts and projected distribution")
q=load("qiskit_results.json")
assert [(x["mode"],x["correct"],x["failure"],x["wrong"]) for x in q["measurements"]]==[("A",0,100,0),("B",98,2,0)]
r=load("offline_results.json")
assert [(x["p"],x["M"],x["remote_CX"]) for x in r["ranks"]]==[(2,3,64),(3,3,120)]
for x in r["ensemble"]:
    assert len(x["records"])==100
    near(x["average_success"],sum(i["success"] for i in x["records"])/100)
    near(x["average_db_fidelity"],sum(i["db_fidelity"] for i in x["records"])/100)
assert load("offline_extra_results.json")["recovery"]["recovered"]==185
print("PASS: Appendix A.2 / Table 7 means, rank counts and recovery")
r=load("soem_results.json")
assert sum(x["trials"] for x in r["ensemble"])==600
assert sum(x["good_offsets"] for x in r["ensemble"])==1157
assert all(x["exact_two_marks"]==x["good_offsets"] for x in r["ensemble"])
assert all(x["unique_five_value"]==x["trials"] for x in r["ensemble"])
assert [(x["rho_lt_quarter"],x["rho_le_quarter"]) for x in r["ensemble"]]==[(2,162),(4,170),(195,195),(195,195),(199,199),(197,197)]
end=load("soem_endtoend.json")
assert sorted([x["correct"] for x in end])==[7,35] and all(x["wrong"]==0 for x in end)
dp=load("soem_rank_dp.json")
a={x["case"]["n"]:next(z for z in x["rows"] if z["M"]==x["M_theorem"]) for x in dp}
near(a[5]["success_lower"],.9264076289135014)
near(a[6]["success_lower"],.9890775936212293)
print("PASS: Appendix A.3 / Tables 8–9 and key-recovery records")
print("Archive checks complete; use run_experiments.py for actual reruns.")
