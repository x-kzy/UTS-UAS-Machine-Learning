"""Jalankan notebook final tanpa mengubah file sumber, lalu ekspor output TABLES."""
from pathlib import Path
import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks" / "UAS_Data_Sensor_dan_Kondisi_Mesin_Industri_B10_Kelompok5_Finale_Akhir.ipynb"
DEST = ROOT / "reproducibility" / "runs"
DEST.mkdir(parents=True, exist_ok=True)
doc = nbformat.read(NB, as_version=4)
doc.cells.append(nbformat.v4.new_code_cell("""
from pathlib import Path
out_tables = OUTPUT / "tables"
out_tables.mkdir(parents=True, exist_ok=True)
for name, frame in TABLES.items():
    frame.to_csv(out_tables / (name + ".csv"), index=True)
print("Artefak runtime:", OUTPUT)
"""))
client = NotebookClient(doc, timeout=-1, kernel_name="python3", resources={"metadata":{"path":str(ROOT)}})
try:
    client.execute()
finally:
    nbformat.write(doc, DEST / "executed_final.ipynb")
