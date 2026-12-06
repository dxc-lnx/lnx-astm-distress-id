import math

import re

def convert_dms_to_dd(s: str) -> float:
    # Matches: 121°48'45.58"W  or  39°43'49.19"N (degree symbol optional spaces)
    m = re.fullmatch(r"""\s*
        (?P<deg>-?\d+)
        [°\s]
        (?P<min>\d+)
        ['’\s]
        (?P<sec>\d+(?:\.\d+)?)
        ["”]?
        \s*(?P<hem>[NSEW])\s*
        """, s, re.X | re.UNICODE)
    if not m:
        raise ValueError(f"Bad DMS string: {s!r}")

    d = int(m.group("deg"))
    mnt = int(m.group("min"))
    sec = float(m.group("sec"))
    hem = m.group("hem").upper()

    dd = abs(d) + mnt/60 + sec/3600
    if hem in "SW":
        dd = -dd
    return dd

def haversine_feet(p1, p2):
    """
    Distance between two (lon, lat) points in feet.
    p1, p2: tuples/lists (lon_deg, lat_deg)
    """
    lon1, lat1 = map(math.radians, p1)
    lon2, lat2 = map(math.radians, p2)

    dlon = lon2 - lon1
    dlat = lat2 - lat1

    a = math.sin(dlat/2)**2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon/2)**2
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))

    R_m = 6_371_008.8            # mean Earth radius in meters
    meters = R_m * c
    feet = meters * 3.280839895  # meters → feet
    return feet

# Example:
# p1 = (-122.4194, 37.7749)  # San Francisco
# p2 = (-118.2437, 34.0522)  # Los Angeles
# print(haversine_feet(p1, p2))  # ≈ 1,901,000 ft

def euclidean_feet(p1, p2):
    """
    Euclidean distance between two (lon, lat) points in feet.
    p1, p2: tuples/lists (lon_deg, lat_deg)
    Note: This is a flat-earth approximation and is less accurate over large distances.
    """
    lon1, lat1 = p1
    lon2, lat2 = p2

    # Approximate conversion factors
    feet_per_degree_lat = 364_000  # Approximate feet per degree latitude
    feet_per_degree_lon = 288_200 * math.cos(math.radians((lat1 + lat2) / 2))  # Varies with latitude

    dlon_feet = (lon2 - lon1) * feet_per_degree_lon
    dlat_feet = (lat2 - lat1) * feet_per_degree_lat

    distance = math.sqrt(dlon_feet**2 + dlat_feet**2)
    return distance


# Example:
p1 = (-121.83568899499457, 39.73393262999842)  # from: GoPro Chico
p2 = (-121.83563877500963, 39.7339473550004)  #
p3 = (-121.8355868, 39.73396234000478)
print(haversine_feet(p1, p2))
print(euclidean_feet(p1, p2))
print(haversine_feet(p2, p3))
print(euclidean_feet(p2, p3))
print(euclidean_feet(p1, p3))
lon = "121°48'45.58\"W"
lat =  "39°43'49.19\"N"
p4 = (convert_dms_to_dd(lon), convert_dms_to_dd(lat))
print(p4)
lon = "121°48'45.72\"W" # from: Google Earth
lat =  "39°43'49.15\"N"
p5 = (convert_dms_to_dd(lon), convert_dms_to_dd(lat))
print(p5)
print(haversine_feet(p4, p5))
print(euclidean_feet(p4, p5))