"""Generate synthetic Pakistani-style receipts/invoices + ground-truth labels.

All names, addresses and amounts are FAKE. Never put real CNICs or personal documents in the repo.

Usage:  python scripts/make_synthetic.py --n 80 --bills 15 --cnics 10 --eobs 10 --superbills 10 --out data
Creates: data/raw/synth_0001.png, data/labels/synth_0001.json, data/labels/synth_0001.txt (full text for WER)
"""
import argparse
import json
import random
from datetime import date, timedelta
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

VENDORS = [
    ("Al-Noor General Store", "Shop 12, Blue Area, Islamabad"),
    ("Bismillah Traders", "Main Bazaar, Saddar, Rawalpindi"),
    ("Karachi Fresh Mart", "Block 5, Clifton, Karachi"),
    ("Lahore Super Bazaar", "MM Alam Road, Gulberg, Lahore"),
    ("Peshawar Dry Fruit House", "Qissa Khwani Bazaar, Peshawar"),
    ("Metro Electric Supply (Demo)", "F-7 Markaz, Islamabad"),
    ("City Pharmacy & Stores", "College Road, Faisalabad"),
]
ITEMS = [
    ("Basmati Rice 5kg", 1450), ("Cooking Oil 1L", 520), ("Sugar 1kg", 165), ("Tea 190g", 350),
    ("Milk 1L", 290), ("Eggs Dozen", 380), ("Flour 10kg", 1350), ("Lux Soap", 120),
    ("Dal Masoor 1kg", 310), ("Salt 800g", 60), ("Biscuits Pack", 80), ("Shampoo 200ml", 410),
]
FONT_CANDIDATES = ["DejaVuSansMono.ttf", "LiberationMono-Regular.ttf", "cour.ttf", "Courier New.ttf"]


def get_font(size: int):
    for name in FONT_CANDIDATES:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size)
    except TypeError:
        return ImageFont.load_default()


def money(x: int) -> str:
    return f"{x:,.2f}"


def make_receipt(rng: random.Random):
    vendor, addr = rng.choice(VENDORS)
    d = date(2024, 1, 1) + timedelta(days=rng.randint(0, 900))
    date_str = d.strftime(rng.choice(["%d/%m/%Y", "%d-%b-%Y", "%d-%m-%Y"]))
    n_items = rng.randint(2, 7)
    chosen = rng.sample(ITEMS, n_items)
    items = []
    for name, price in chosen:
        qty = rng.randint(1, 3)
        items.append({"name": name, "qty": qty, "price": float(price)})
    total = sum(i["qty"] * i["price"] for i in items)

    lines = [vendor, addr, f"Tel: 0300-{rng.randint(1000000, 9999999)}", "-" * 40,
             f"Invoice #: INV-{rng.randint(10000, 99999)}", f"Date: {date_str}", "-" * 40,
             f"{'Item':<20}{'Qty':>4}{'Price':>8}{'Amount':>8}"]
    for i in items:
        lines.append(f"{i['name']:<20}{i['qty']:>4}{int(i['price']):>8}{int(i['qty'] * i['price']):>8}")
    lines += ["-" * 40, f"TOTAL (PKR): {money(int(total))}", "", "Thank you for shopping!"]

    label = {"vendor": vendor, "date": d.isoformat(), "total": float(total), "currency": "PKR", "items": items}
    return lines, label


def render(lines, rng: random.Random, width: int = 620) -> Image.Image:
    font = get_font(rng.choice([18, 20, 22]))
    line_h = font.size + 8
    w, h = width, line_h * (len(lines) + 4) + 40
    img = Image.new("L", (w, h), color=rng.randint(235, 255))
    draw = ImageDraw.Draw(img)
    y = 25
    for ln in lines:
        draw.text((20, y), ln, fill=rng.randint(0, 50), font=font)
        y += line_h
    # camera-like artefacts: small rotation, noise, brightness
    img = img.rotate(rng.uniform(-3, 3), expand=True, fillcolor=255, resample=Image.BICUBIC)
    arr = np.array(img).astype(np.float32)
    arr += np.random.default_rng(rng.randint(0, 10**6)).normal(0, rng.uniform(2, 10), arr.shape)
    arr *= rng.uniform(0.85, 1.05)
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


UTILITIES = [
    ("Demo Power Company (DPC)", "ELECTRICITY BILL", "Units Consumed"),
    ("Sample Gas Utilities Ltd", "GAS BILL", "Units Consumed"),
    ("Example Water Board", "WATER BILL", "Units Consumed"),
]
FAKE_NAMES = ["Ali Raza", "Ayesha Khan", "Usman Tariq", "Sana Malik", "Hamza Iqbal", "Fatima Noor", "Bilal Ahmed", "Zainab Hussain"]
FAKE_FATHERS = ["Muhammad Aslam", "Abdul Rehman", "Tariq Mehmood", "Ghulam Abbas", "Nadeem Akhtar"]


def make_bill(rng: random.Random):
    util, title, units_label = rng.choice(UTILITIES)
    issue = date(2025, 1, 1) + timedelta(days=rng.randint(0, 600))
    due = issue + timedelta(days=rng.randint(10, 15))
    units = rng.randint(80, 650)
    amount = int(units * rng.uniform(22, 48) + rng.randint(100, 400))
    name = rng.choice(FAKE_NAMES)
    ref = "".join(str(rng.randint(0, 9)) for _ in range(14))
    month = issue.strftime("%b-%Y")
    fmt = rng.choice(["%d/%m/%Y", "%d-%b-%Y"])
    lines = [util, title, "(SAMPLE - NOT A REAL BILL)", "-" * 40,
             f"Consumer Name: {name}", f"Reference No: {ref}", f"Billing Month: {month}",
             f"Issue Date: {issue.strftime(fmt)}", f"{units_label}: {units}",
             f"Due Date: {due.strftime(fmt)}", "-" * 40, f"Amount Payable (Rs): {money(amount)}",
             "", "Please pay before the due date."]
    label = {"doc_type": "bill", "vendor": util, "date": issue.isoformat(), "total": float(amount), "currency": "PKR",
             "extra": {"customer_name": name, "reference_no": ref, "billing_month": month,
                       "units": float(units), "due_date": due.isoformat()}}
    return lines, label


def make_cnic(rng: random.Random):
    """FAKE specimen: province code 99999 does not exist, image says SPECIMEN. Never use real CNICs."""
    gender = rng.choice(["M", "F"])
    last = rng.choice([1, 3, 5, 7, 9] if gender == "M" else [0, 2, 4, 6, 8])
    number = f"99999-{rng.randint(1000000, 9999999)}-{last}"
    dob = date(1970, 1, 1) + timedelta(days=rng.randint(0, 11000))
    issue = date(2018, 1, 1) + timedelta(days=rng.randint(0, 1500))
    expiry = issue.replace(year=issue.year + 10)
    name, father = rng.choice(FAKE_NAMES), rng.choice(FAKE_FATHERS)
    f = "%d.%m.%Y"
    lines = ["ISLAMIC REPUBLIC OF PAKISTAN", "NATIONAL IDENTITY CARD", "*** SPECIMEN - FAKE SAMPLE ***", "",
             f"Name: {name}", f"Father Name: {father}", f"Gender: {gender}", "Country of Stay: Pakistan",
             f"Identity Number: {number}", f"Date of Birth: {dob.strftime(f)}",
             f"Date of Issue: {issue.strftime(f)}", f"Date of Expiry: {expiry.strftime(f)}"]
    label = {"doc_type": "cnic", "vendor": None, "date": None, "total": None, "currency": None,
             "extra": {"name": name, "father_name": father, "gender": gender, "cnic_number": number,
                       "date_of_birth": dob.isoformat(), "date_of_issue": issue.isoformat(),
                       "date_of_expiry": expiry.isoformat()}}
    return lines, label


# ---------------------------------------------------------------- medical (US style, 100% fake)
PAYERS = ["Sample Health Plan", "Example Insurance Co", "Demo Mutual Health"]
CLINICS = ["Demo Family Clinic", "Example Diagnostics Lab", "Sample Pediatric Care"]
SERVICES = [("99213", 150.0), ("99214", 215.0), ("85025", 40.0), ("80053", 55.0), ("71046", 120.0), ("93000", 65.0),
            ("36415", 15.0), ("81002", 12.0)]
ICD10 = ["J06.9", "R05.9", "I10", "E11.9", "M54.5", "K21.9", "Z00.00", "R51.9"]


def _luhn_ok(num: str) -> bool:
    total = 0
    for i, ch in enumerate(reversed(num)):
        d = int(ch)
        if i % 2 == 1:
            d = d * 2 - 9 if d * 2 > 9 else d * 2
        total += d
    return total % 10 == 0


def fake_npi(rng: random.Random) -> str:
    """Passes the NPI check digit but starts with 9, and real NPIs start with 1 or 2, so it can never be a real provider."""
    payload = "9" + "".join(str(rng.randint(0, 9)) for _ in range(8))
    return next(payload + str(d) for d in range(10) if _luhn_ok("80840" + payload + str(d)))


def _digits(rng, n):
    return "".join(str(rng.randint(0, 9)) for _ in range(n))


def make_eob(rng: random.Random):
    payer, patient = rng.choice(PAYERS), rng.choice(FAKE_NAMES)
    dos = date(2025, 1, 1) + timedelta(days=rng.randint(0, 500))
    pay = dos + timedelta(days=rng.randint(10, 30))
    claim, member, check = f"CLM-{dos.year}-{rng.randint(100000, 999999)}", "MBR" + _digits(rng, 9), _digits(rng, 8)
    rows = []
    for cpt, charge in rng.sample(SERVICES, rng.randint(2, 4)):
        billed = float(charge)
        allowed = round(billed * rng.uniform(0.4, 0.8), 2)
        pr = round(allowed * rng.choice([0, 0.1, 0.2]), 2)
        rows.append({"dos": dos.isoformat(), "cpt": cpt, "billed": billed, "allowed": allowed,
                     "paid": round(allowed - pr, 2), "patient_resp": pr, "reason": "CO-45" + (", PR-2" if pr > 0 else "")})
    tot = {k: round(sum(r[k] for r in rows), 2) for k in ("billed", "allowed", "paid", "patient_resp")}
    d = dos.strftime("%m/%d/%Y")
    lines = ["EXPLANATION OF BENEFITS", "(SAMPLE - NOT A REAL DOCUMENT)", "-" * 66,
             f"Payer: {payer}", f"Check/EFT No: {check}", f"Payment Date: {pay.strftime('%m/%d/%Y')}",
             f"Patient Name: {patient}", f"Claim Number: {claim}", f"Member ID: {member}", "-" * 66,
             "DOS        CPT     Billed  Allowed     Paid  PatResp Reason"]
    lines += [f"{d} {r['cpt']} {r['billed']:>8.2f} {r['allowed']:>8.2f} {r['paid']:>8.2f} {r['patient_resp']:>8.2f} {r['reason']}"
              for r in rows]
    lines += ["-" * 66, f"Totals           {tot['billed']:>8.2f} {tot['allowed']:>8.2f} {tot['paid']:>8.2f} {tot['patient_resp']:>8.2f}"]
    label = {"doc_type": "eob", "vendor": payer, "date": pay.isoformat(), "total": tot["paid"], "currency": "USD",
             "extra": {"patient_name": patient, "claim_number": claim, "member_id": member, "check_number": check,
                       "total_billed": tot["billed"], "total_allowed": tot["allowed"], "total_patient_resp": tot["patient_resp"]},
             "lines": rows}
    return lines, label


def make_superbill(rng: random.Random):
    clinic, patient = rng.choice(CLINICS), rng.choice(FAKE_NAMES)
    npi, insurance = fake_npi(rng), "INS" + _digits(rng, 9)
    dos = date(2025, 1, 1) + timedelta(days=rng.randint(0, 500))
    dob = date(1960, 1, 1) + timedelta(days=rng.randint(0, 17000))
    codes = rng.sample(ICD10, rng.randint(1, 3))
    rows = []
    for cpt, charge in rng.sample(SERVICES, rng.randint(2, 4)):
        ptr = ",".join(rng.sample("ABC"[: len(codes)], rng.randint(1, min(2, len(codes)))))
        rows.append({"dos": dos.isoformat(), "cpt": cpt, "modifier": rng.choice([None, None, "25", "59"]),
                     "dx_pointer": ptr, "units": float(rng.randint(1, 2)), "charge": float(charge)})
    total = round(sum(r["charge"] * 1 for r in rows), 2)
    lines = ["SUPERBILL / ENCOUNTER FORM", "(SAMPLE - NOT A REAL DOCUMENT)", "-" * 60,
             f"Provider: {clinic}", f"Provider NPI: {npi}", f"Patient Name: {patient}",
             f"Patient DOB: {dob.strftime('%m/%d/%Y')}", f"Insurance ID: {insurance}",
             f"Date of Service: {dos.strftime('%m/%d/%Y')}", f"Diagnosis (ICD-10): {', '.join(codes)}", "-" * 60,
             "CPT   Mod  Dx   Units  Charge"]
    lines += [f"{r['cpt']:<6}{(r['modifier'] or ''):<5}{r['dx_pointer']:<5}{int(r['units']):<7}{r['charge']:>8.2f}" for r in rows]
    lines += ["-" * 60, f"Total Charges: ${total:,.2f}"]
    label = {"doc_type": "superbill", "vendor": clinic, "date": dos.isoformat(), "total": total, "currency": "USD",
             "extra": {"provider_npi": npi, "patient_name": patient, "patient_dob": dob.isoformat(),
                       "insurance_id": insurance, "diagnosis_codes": ", ".join(codes)},
             "lines": rows}
    return lines, label


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=80)
    ap.add_argument("--out", default="data")
    ap.add_argument("--bills", type=int, default=15, help="utility bills (synth_bill_XXXX)")
    ap.add_argument("--cnics", type=int, default=10, help="FAKE CNIC specimens (synth_cnic_XXXX)")
    ap.add_argument("--eobs", type=int, default=10, help="medical EOBs (synth_eob_XXXX)")
    ap.add_argument("--superbills", type=int, default=10, help="medical superbills (synth_superbill_XXXX)")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    raw, labels = Path(a.out) / "raw", Path(a.out) / "labels"
    raw.mkdir(parents=True, exist_ok=True)
    labels.mkdir(parents=True, exist_ok=True)
    rng = random.Random(a.seed)

    for k in range(1, a.n + 1):
        lines, label = make_receipt(rng)
        stem = f"synth_{k:04d}"
        render(lines, rng).save(raw / f"{stem}.png")
        (labels / f"{stem}.json").write_text(json.dumps(label, indent=2))
        (labels / f"{stem}.txt").write_text("\n".join(lines))
    kinds = (("bill", make_bill, a.bills, 1, 620), ("cnic", make_cnic, a.cnics, 2, 620),
             ("eob", make_eob, a.eobs, 3, 1050), ("superbill", make_superbill, a.superbills, 4, 1050))
    for kind, maker, count, seed_off, width in kinds:
        krng = random.Random(a.seed + seed_off)
        for k in range(1, count + 1):
            lines, label = maker(krng)
            stem = f"synth_{kind}_{k:04d}"
            render(lines, krng, width).save(raw / f"{stem}.png")
            (labels / f"{stem}.json").write_text(json.dumps(label, indent=2))
            (labels / f"{stem}.txt").write_text("\n".join(lines))
    print(f"Wrote {a.n} receipts to {raw} and labels to {labels}")


if __name__ == "__main__":
    main()
