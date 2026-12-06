# Navaids

`*_navaids.csv` are extracts of the **OurAirports** navaid database, which is
public domain and carries every navaid worldwide with coordinates:

    https://davidmegginson.github.io/ourairports-data/navaids.csv

Filtered to a 0.4 degree margin around each network's vertiports. Columns:
ident, name, type (VOR / VOR-DME / VORTAC / NDB / TACAN), latitude_deg,
longitude_deg, elevation_ft.

WHY THESE MATTER. Victor airways are built VOR-to-VOR, so the VORTACs here are
the skeleton of the published low-altitude route structure a regional network
would actually use. For Tennessee that is BNA (Nashville), VXV (Volunteer /
Knoxville), HCH (Hinch Mountain), GQO (Choo Choo / Chattanooga), HMV (Holston
Mountain), SOT (Snowbird), LVT (Livingston), SYI (Shelbyville) and UXM
(Tullahoma).

The authoritative source is the FAA's 28-day NASR subscription, which also
carries the airways themselves and named RNAV fixes. OurAirports is used here
because it is a single public-domain CSV and sufficient to place the navaids;
move to NASR if the airway segments themselves are needed.

Refresh with:

    curl -o navaids.csv https://davidmegginson.github.io/ourairports-data/navaids.csv
