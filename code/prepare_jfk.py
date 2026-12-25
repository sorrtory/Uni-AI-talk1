import argparse
import csv
import hashlib
import json
from collections import Counter
from io import TextIOWrapper
from pathlib import Path
from zipfile import ZipFile


DATA = Path(__file__).with_name("data") / "jfk"
TABLE_ID = "jfk_december_2023"
BTS_URL = "https://transtats.bts.gov/PREZIP/On_Time_Reporting_Carrier_On_Time_Performance_(1987_present)_2023_12.zip"
AIRPORTS_URL = "https://davidmegginson.github.io/ourairports-data/airports.csv"
_COLUMNS = ("FlightDate", "Carrier", "FlightNumber", "Destination", "DepartureDelayMinutes")


def read_flights(path: Path) -> list[tuple[str, str, str, str, int]]:
    flights = []
    with ZipFile(path) as archive:
        filename, = [name for name in archive.namelist() if name.lower().endswith(".csv")]
        with TextIOWrapper(archive.open(filename), encoding="utf-8-sig", newline="") as file:
            for row in csv.DictReader(file):
                if row["Origin"] == "JFK" and row["Cancelled"] == "0.00" and row["DepDelay"]:
                    flights.append((
                        row["FlightDate"], row["Reporting_Airline"],
                        row["Flight_Number_Reporting_Airline"], row["Dest"], int(float(row["DepDelay"])),
                    ))
    if not flights or any(not row[0].startswith("2023-12-") for row in flights):
        raise ValueError("Expected December 2023 departures from JFK")
    return sorted(flights)


def read_airports(path: Path, destinations: set[str]) -> dict[str, dict[str, str]]:
    rows = []
    with path.open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            if row["ident"] == "KPBI":
                # Use the airport code and name for the schedule period in BTS.
                row.update(iata_code="PBI", name="Palm Beach International Airport")
            if row["iata_code"] in destinations and row["iso_country"] in {"US", "PR", "VI"} and row["type"] != "closed":
                rows.append(row)
    airports = {row["iata_code"]: row for row in rows}
    if len(airports) != len(rows) or airports.keys() != destinations:
        raise ValueError(f"Airport metadata missing or ambiguous: {destinations - airports.keys()}")
    return airports


def make_questions(flights: list[tuple], airports: dict[str, dict[str, str]]) -> list[dict]:
    questions = []

    def add(kind, prompt, answer, index, **evidence):
        questions.append({
            "question_id": f"{kind}-{index}", "table_id": TABLE_ID,
            "split": "pilot" if index == 0 else "evaluation", "kind": kind,
            "question": prompt, "reference": str(answer), "reference_evidence": evidence,
        })

    keys = Counter(row[:3] for row in flights)
    for index, day in enumerate((5, 6, 12, 19, 26)):
        date = f"2023-12-{day:02d}"
        date_rows = [row for row in flights if row[0] == date and keys[row[:3]] == 1]
        _, carrier, number, _, delay = date_rows[len(date_rows) // 2]
        add("lookup", f"What was the departure delay in minutes for JFK flight {carrier} {number} on {date}?",
            delay, index, flight=[date, carrier, number])

    for index, (first, last) in enumerate(((29, 31), (1, 7), (8, 14), (15, 21), (22, 28))):
        start, stop = f"2023-12-{first:02d}", f"2023-12-{last:02d}"
        counts = Counter(dest for date, _, _, dest, delay in flights if start <= date <= stop and delay > 60)
        dest = min(counts, key=lambda code: (-counts[code], code))
        elevation = airports[dest]["elevation_ft"]
        if not elevation:
            raise ValueError(f"Missing reference elevation for {dest}")
        add("table-to-text",
            f"What elevation in feet does the airport directory give for the destination with the most flights "
            f"departing JFK more than 60 minutes late from {start} through {stop} inclusive? "
            "Break ties by the alphabetically first IATA code.",
            elevation, index, destination=dest, qualifying_flights=counts[dest])

    for index, code in enumerate(("BOS", "MIA", "LAX", "SEA", "SFO")):
        info = airports[code]
        city, elevation = info["municipality"], info["elevation_ft"]
        if sum((row["municipality"], row["elevation_ft"]) == (city, elevation) for row in airports.values()) != 1:
            raise ValueError(f"Airport description is ambiguous: {code}")
        count = sum(dest == code and delay > 60 for _, _, _, dest, delay in flights)
        add("text-to-table",
            f"The airport directory lists a destination airport in {city} with elevation {elevation} feet. "
            "How many JFK flights to that airport departed more than 60 minutes late in December 2023?",
            count, index, destination=code)
    return questions


def prepare(bts_path: Path, airports_path: Path) -> None:
    flights = read_flights(bts_path)
    airports = read_airports(airports_path, {row[3] for row in flights})
    questions = make_questions(flights, airports)
    passages = {
        f"https://ourairports.com/airports/{row['ident']}/":
        f"{row['name']} has IATA code {code}. Its municipality is {row['municipality']}. "
        f"Its elevation is {row['elevation_ft']} feet above sea level."
        for code, row in sorted(airports.items())
    }
    data = {TABLE_ID: {
        "table": {
            "title": "Completed JFK departures with a recorded delay, December 2023",
            "header": [[column] for column in _COLUMNS],
            "data": [[[str(value)] for value in row] for row in flights],
        },
        "passages": passages,
    }}
    sources = {}
    for url, path in ((BTS_URL, bts_path), (AIRPORTS_URL, airports_path)):
        with path.open("rb") as file:
            sources[url] = hashlib.file_digest(file, "sha256").hexdigest()
    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / "evidence.json").write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    (DATA / "protocol.json").write_text(json.dumps({
        "source_sha256": sources, "departure_rows": len(flights), "airport_passages": len(airports),
        "questions": questions,
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"{len(flights)} departures, {len(airports)} airports, {len(questions)} questions including pilot")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare the fixed JFK experiment and its reference answers.")
    parser.add_argument("bts_zip", type=Path)
    parser.add_argument("airports_csv", type=Path)
    args = parser.parse_args()
    prepare(args.bts_zip, args.airports_csv)
