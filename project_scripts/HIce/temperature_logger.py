import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import re
from datetime import datetime

# =========================
# CONFIG
# =========================
file_t1 = Path(r"C:\Users\ecimoli\Dropbox\4_JSPS_Hokkaido\ILTS_experiment\temperature_data\T1\F1T1.csv")
file_t2 = Path(r"C:\Users\ecimoli\Dropbox\4_JSPS_Hokkaido\ILTS_experiment\temperature_data\T2\F1T2.csv")  # <-- updated
invert_y = True
save_plot_png = True

# =========================
# SHARED PARSER
# =========================
def load_decode(filepath: Path, drop_first_row: bool = True, block_size: int = 6):
    minutes_in_block = np.array([0, 10, 20, 30, 40, 50], dtype=int)

    headers = ["Time"]
    for i in range(14):
        headers.extend([f"Sensor_{i}_ID", f"Sensor_{i}_Address", f"Sensor_{i}_Temp"])
    headers.append("EndFlag")

    df = pd.read_csv(filepath, sep=r"[\s,;]+", header=None, names=headers, engine="python")
    df = df.drop(columns=["EndFlag"] + [f"Sensor_{i}_ID" for i in range(14)], errors="ignore")

    if drop_first_row and len(df) > 0:
        df = df.iloc[1:].reset_index(drop=True)
    else:
        df = df.reset_index(drop=True)

    df["Time"] = df["Time"].astype(str)
    df["block"] = (df.index // block_size).astype(int)
    df["pos_in_block"] = (df.index % block_size).astype(int)

    def digits_only(s):
        return "".join(re.findall(r"\d", s if isinstance(s, str) else str(s)))

    def find_time_hhmm(d):
        n = len(d)
        for i in range(1, n - 3):
            try:
                hh = int(d[i:i+2]); mm = int(d[i+2:i+4])
                if 0 <= hh <= 23 and 0 <= mm <= 59:
                    return hh, mm
            except Exception:
                pass
        return None

    def find_date_ddmmyy(d):
        n = len(d)
        last_valid = None
        for i in range(0, n - 5):
            try:
                dd = int(d[i:i+2]); mo = int(d[i+2:i+4]); yy = int(d[i+4:i+6])
                if 1 <= dd <= 31 and 1 <= mo <= 12:
                    last_valid = (dd, mo, 2000 + yy)
            except Exception:
                pass
        return last_valid

    def parse_block0_datetime_from_token(tok):
        d = digits_only(tok)
        if len(d) < 10:
            return None
        t = find_time_hhmm(d)
        date = find_date_ddmmyy(d)
        if t is None or date is None:
            return None
        hh, mm = t
        dd, mo, year = date
        try:
            return datetime(year, mo, dd, hh, mm, 0)
        except Exception:
            return None

    block0 = df[df["pos_in_block"] == 0][["block", "Time"]].copy()
    block0["block_start"] = block0["Time"].apply(parse_block0_datetime_from_token)

    df = df.merge(block0[["block", "block_start"]], on="block", how="left")

    block_start_dt64 = pd.to_datetime(df["block_start"], errors="coerce")
    minute_offsets = minutes_in_block[df["pos_in_block"].to_numpy()]
    df["Decoded_Time"] = block_start_dt64 + pd.to_timedelta(minute_offsets, unit="m")

    df["Date"] = df["Decoded_Time"].dt.strftime("%d/%m/%Y")
    df["Time_str"] = df["Decoded_Time"].dt.strftime("%H:%M")

    temp_cols = [c for c in df.columns if c.endswith("_Temp")]
    for c in temp_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    return df, temp_cols

# =========================
# LOAD BOTH TANKS
# =========================
df1, temp_cols1 = load_decode(file_t1, drop_first_row=True)
df2, temp_cols2 = load_decode(file_t2, drop_first_row=True)

if df1["Decoded_Time"].notna().sum() == 0:
    raise RuntimeError("Tank 1 Decoded_Time is empty. Check the T1 file and row-0 time token format.")
if df2["Decoded_Time"].notna().sum() == 0:
    raise RuntimeError("Tank 2 Decoded_Time is empty. Check the T2 file and row-0 time token format.")

# =========================
# PLOT BOTH ON ONE FIGURE
# =========================
plt.figure(figsize=(15, 7))

num_sensors = len(temp_cols1)  # should be 14
palette = plt.cm.tab20.colors if num_sensors > 10 else plt.cm.tab10.colors

# Tank 1: solid
for i, col in enumerate(temp_cols1):
    label = f"T1 {col.replace('_Temp','')}"
    plt.plot(df1["Decoded_Time"], df1[col], label=label, color=palette[i % len(palette)], linewidth=2, linestyle="-")

# Tank 2: dashed, same colors
for i, col in enumerate(temp_cols2):
    label = f"T2 {col.replace('_Temp','')}"
    plt.plot(df2["Decoded_Time"], df2[col], label=label, color=palette[i % len(palette)], linewidth=2, linestyle="--")

plt.xlabel("Time (Date and Hour)")
plt.ylabel("Temperature (°C)")
plt.title("Temperature Over Time — Tank 1 (solid) vs Tank 2 (dashed)")
plt.grid(True, linestyle="--", alpha=0.4)

if invert_y:
    plt.gca().invert_yaxis()

ax = plt.gca()
ax.xaxis.set_major_formatter(mdates.DateFormatter("%d/%m %H:%M"))
ax.xaxis.set_major_locator(mdates.AutoDateLocator())
plt.xticks(rotation=45, ha="right")

plt.legend(title="Tank & Sensor", bbox_to_anchor=(1.02, 1), loc="upper left", fontsize="small", ncol=1)
plt.tight_layout()

if save_plot_png:
    out_png = file_t1.with_name("T1_T2_decoded_time_plot.png")
    plt.savefig(out_png, dpi=200)
    print(f"📊 Plot saved: {out_png}")

plt.show()
