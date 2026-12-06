"""외부 공개 자료 내려받기 → data/ (모두 키·로그인 없음).

python fetch.py weather   ERA5 일 단위 (Open-Meteo archive, models=era5) — 정점이 속한 0.25° 격자별
python fetch.py osm       OSM 시설 (Overpass): 하수처리장, 하천·배수로, 항구·마리나, 부두, 배출구
python fetch.py dem       AWS Terrain Tiles (Terrarium PNG, z12 ≈ 30m) — 정점 주변 고도·경사
python fetch.py tiles     Esri World Imagery 위성 타일 (z17, 3×3 → 약 900m) — LLM 판독용, data/tiles/
"""
import io, json, sys, time
import numpy as np, pandas as pd, requests

D = 'data/'
UA = {'User-Agent': 'beach-bacteria-research/0.1'}


def stations():
    """해수(Saltwater) 정점만. 좌표는 정점 좌표, 없으면 해변 좌표."""
    s = pd.read_csv(D + 'stations.csv', encoding='utf-8-sig')
    s = s[s.WaterBodyClass == 'Saltwater'].copy()
    s['lat'] = s.Station_UpperLat.fillna(s.Beach_UpperLat)
    s['lng'] = s.Station_UpperLon.fillna(s.Beach_UpperLon)
    s = s[s.lat.between(32, 42.1) & s.lng.between(-125, -114)]
    return s[['Station_id', 'BeachName_id', 'Station_Name', 'Beach_Name', 'WaterBodyType', 'lat', 'lng']].reset_index(drop=True)


def cell(lat, lng):
    return (np.round(lat / 0.25) * 0.25).round(2), (np.round(lng / 0.25) * 0.25).round(2)


def weather(start='2004-11-01', end='2025-12-31'):
    s = stations()
    s['clat'], s['clng'] = cell(s.lat, s.lng)
    cells = s[['clat', 'clng']].drop_duplicates().values
    out = []
    for i, (la, ln) in enumerate(cells):
        for attempt in range(5):
            r = requests.get('https://archive-api.open-meteo.com/v1/archive', headers=UA, timeout=120, params=dict(
                latitude=la, longitude=ln, start_date=start, end_date=end, models='era5', timezone='America/Los_Angeles',
                daily='precipitation_sum,temperature_2m_max,wind_speed_10m_max,wind_direction_10m_dominant,shortwave_radiation_sum'))
            if r.ok:
                break
            time.sleep(60 * (attempt + 1))  # 요청 한도 → 기다렸다 다시
        r.raise_for_status()
        d = pd.DataFrame(r.json()['daily']).rename(columns={'time': 'date'})
        d['clat'], d['clng'] = la, ln
        out.append(d); print(f'weather {i + 1}/{len(cells)}', flush=True)
        time.sleep(2)
    pd.concat(out).to_csv(D + 'weather_era5.csv', index=False)


def weather_ghcn(max_km=25, k=3):
    """NOAA GHCN-Daily 관측소 일 강수(PRCP)·최고기온(TMAX)·평균풍속(AWND) — 키 없음.
    정점마다 2005–2025 강수 자료가 있는 가장 가까운 관측소 k곳(max_km 안)을 고르고, 날마다 가까운 순으로 처음 있는 값을 쓴다.
    (Open-Meteo ERA5는 시간당 호출 한도 때문에 21년 × 64격자를 받을 수 없어 바꿈)"""
    from concurrent.futures import ThreadPoolExecutor
    inv = pd.read_fwf(D + 'ghcnd-inventory.txt', colspecs=[(0, 11), (12, 20), (21, 30), (31, 35), (36, 40), (41, 45)],
                      names=['id', 'lat', 'lng', 'el', 'first', 'last'])
    p = inv[(inv.el == 'PRCP') & (inv['first'] <= 2006) & (inv['last'] >= 2025) & inv.id.str.startswith('US')
            & inv.lat.between(32, 42.5) & inv.lng.between(-125, -116)]
    s = stations()
    dy = (s.lat.values[:, None] - p.lat.values[None]) * 111
    dx = (s.lng.values[:, None] - p.lng.values[None]) * 111 * np.cos(np.radians(s.lat.values[:, None]))
    dist = np.hypot(dx, dy)
    order = np.argsort(dist, 1)[:, :k]
    pick = [[p.id.values[j] for j in row if dist[i, j] <= max_km] for i, row in enumerate(order)]
    need = sorted({x for row in pick for x in row})
    print('ghcn stations', len(need), 'beach stations without any', sum(not r for r in pick), flush=True)

    def get(sid):  # NCEI access API: 필요한 기간·변수만 (전체 이력 파일은 서버가 느려 너무 큼). units=metric → mm, °C, m/s
        url = ('https://www.ncei.noaa.gov/access/services/data/v1?dataset=daily-summaries&dataTypes=PRCP,TMAX,AWND'
               f'&stations={sid}&startDate=2004-11-01&endDate=2025-12-31&format=csv&units=metric')
        for attempt in range(4):
            try:
                r = requests.get(url, headers=UA, timeout=300); r.raise_for_status(); break
            except requests.RequestException:
                time.sleep(20 * (attempt + 1))
        d = pd.read_csv(io.StringIO(r.text), parse_dates=['DATE'])
        for c in ('PRCP', 'TMAX', 'AWND'):
            d[c] = pd.to_numeric(d[c], errors='coerce') if c in d else np.nan
        d['ghcn'] = sid
        print('ghcn', sid, len(d), flush=True)
        return d[['DATE', 'PRCP', 'TMAX', 'AWND', 'ghcn']]

    with ThreadPoolExecutor(8) as ex:
        g = pd.concat(list(ex.map(get, need)))
    g.to_csv(D + 'ghcn_daily.csv', index=False)
    pd.DataFrame([(sid, ' '.join(r)) for sid, r in zip(s.Station_id, pick)], columns=['Station_id', 'ghcn_ids']).to_csv(D + 'ghcn_pick.csv', index=False)


OSM_QUERIES = {  # 캘리포니아 해안 띠 (bbox) 안의 시설 — 노드 또는 면/선의 중심점
    'wwtp': 'nwr["man_made"="wastewater_plant"]',
    'outfall': 'nwr["man_made"~"outfall|storm_drain"]',
    'marina': 'nwr["leisure"="marina"]',
    'harbour': 'nwr["harbour"="yes"];nwr["landuse"="harbour"];nwr["industrial"="port"]',
    'pier': 'nwr["man_made"="pier"]',
    'river': 'way["waterway"="river"]',
    'stream': 'way["waterway"~"stream|canal|drain|ditch"]',
    'lagoon': 'nwr["water"~"lagoon|estuary"]',
    'dog_park': 'nwr["leisure"="dog_park"]',
    'toilets': 'nwr["amenity"="toilets"]',
    'farm': 'way["landuse"~"farmland|farmyard|meadow|orchard"]',
    'residential': 'way["landuse"="residential"]',
}


MIRRORS = ['overpass-api.de', 'overpass.kumi.systems', 'maps.mail.ru/osm/tools/overpass']  # 하나가 고장 나면 다음으로


def _kind(t):
    """OSM 태그 → OSM_QUERIES의 종류 이름 (질의를 격자당 한 번으로 합쳐서 받은 뒤 나눔)."""
    mm, wt, lu = t.get('man_made', ''), t.get('waterway', ''), t.get('landuse', '')
    if mm == 'wastewater_plant': return 'wwtp'
    if mm in ('outfall', 'storm_drain'): return 'outfall'
    if t.get('leisure') == 'marina': return 'marina'
    if t.get('harbour') == 'yes' or lu == 'harbour' or t.get('industrial') == 'port': return 'harbour'
    if mm == 'pier': return 'pier'
    if wt == 'river': return 'river'
    if wt in ('stream', 'canal', 'drain', 'ditch'): return 'stream'
    if t.get('water') in ('lagoon', 'estuary'): return 'lagoon'
    if t.get('leisure') == 'dog_park': return 'dog_park'
    if t.get('amenity') == 'toilets': return 'toilets'
    if lu in ('farmland', 'farmyard', 'meadow', 'orchard'): return 'farm'
    if lu == 'residential': return 'residential'


def osm():
    """정점 주변 0.5° 격자마다 질의 2번(점·면 시설 중심점 / 물길 선 꼭짓점) → data/osm/cell_*.csv에 저장(끊겨도 이어받기).
    ponytail: 면 시설은 중심점만 씀 — 큰 농지·주거지는 면적이 거리보다 중요하면 폴리곤으로 바꿀 것."""
    import os
    from concurrent.futures import ThreadPoolExecutor
    os.makedirs(D + 'osm', exist_ok=True)
    s = stations()
    cells = sorted({(np.floor((la + a) * 2) / 2, np.floor((ln + b) * 2) / 2) for la, ln in s[['lat', 'lng']].values
                    for a in (-0.15, 0, 0.15) for b in (-0.15, 0, 0.15)})  # 정점 ±약 15km를 덮는 격자
    point_q = ';'.join(p for k, q in OSM_QUERIES.items() if k not in ('river', 'stream') for p in q.split(';'))
    line_q = ';'.join(OSM_QUERIES[k] for k in ('river', 'stream'))

    def ask(body, i):
        for attempt in range(8):
            host = MIRRORS[(i + attempt) % len(MIRRORS)]
            try:
                r = requests.post(f'https://{host}/api/interpreter', data={'data': body}, headers=UA, timeout=400)
                r.raise_for_status(); return r.json()['elements']
            except (requests.RequestException, ValueError) as ex:
                print('retry', host, str(ex)[:60], flush=True)
                time.sleep(10 * (attempt + 1))
        raise RuntimeError('overpass failed')

    def one(i_cell):
        i, (la, ln) = i_cell
        path = f'{D}osm/cell_{la}_{ln}.csv'
        if os.path.exists(path):
            return
        bb = f'({la},{ln},{la + 0.5},{ln + 0.5})'
        rows = []
        for e in ask(f'[out:json][timeout:300];({"".join(p + bb + ";" for p in point_q.split(";"))});out tags center;', i):
            c, k = e.get('center', e), _kind(e.get('tags', {}))
            if k and 'lat' in c:
                rows.append((k, c['lat'], c['lon']))
        for e in ask(f'[out:json][timeout:300];({"".join(p + bb + ";" for p in line_q.split(";"))});out tags geom;', i + 1):
            k = _kind(e.get('tags', {}))
            rows += [(k, p['lat'], p['lon']) for p in e.get('geometry', [])[::3]]  # 꼭짓점 3개 중 1개
        pd.DataFrame(rows, columns=['kind', 'lat', 'lng']).to_csv(path, index=False)
        print('cell', la, ln, len(rows), flush=True)

    with ThreadPoolExecutor(len(MIRRORS)) as ex:  # 미러당 동시 1건 (IP당 슬롯 제한)
        list(ex.map(one, enumerate(cells)))
    files = [f for f in os.listdir(D + 'osm') if f.startswith('cell_')]
    pd.concat([pd.read_csv(D + 'osm/' + f) for f in files]).drop_duplicates().to_csv(D + 'osm_features.csv', index=False)
    print('osm done', len(files), 'cells', flush=True)


def _tile_xy(lat, lng, z):
    n = 2 ** z
    x = (lng + 180) / 360 * n
    y = (1 - np.log(np.tan(np.radians(lat)) + 1 / np.cos(np.radians(lat))) / np.pi) / 2 * n
    return x, y


def dem(z=12, radii=(500, 2000, 5000)):
    """정점 주변 원 안의 고도·경사 통계. 바다(고도 ≤ 0)는 빼고 육지만. Terrarium: h = R·256 + G + B/256 − 32768."""
    from PIL import Image
    s, cache, rows = stations(), {}, []

    def tile(x, y):
        if (x, y) not in cache:
            r = requests.get(f'https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png', headers=UA, timeout=60)
            r.raise_for_status()
            a = np.asarray(Image.open(io.BytesIO(r.content)).convert('RGB')).astype(float)
            cache[(x, y)] = a[..., 0] * 256 + a[..., 1] + a[..., 2] / 256 - 32768
        return cache[(x, y)]

    from concurrent.futures import ThreadPoolExecutor
    need = set()
    for la, ln in s[['lat', 'lng']].values:  # 필요한 타일을 먼저 병렬로 받음 (타일 서버가 연결당 느림)
        fx, fy = _tile_xy(la, ln, z)
        R = max(radii) / (156543.03 * np.cos(np.radians(la)) / 2 ** z) / 256
        need |= {(x, y) for x in range(int(fx - R), int(fx + R) + 1) for y in range(int(fy - R), int(fy + R) + 1)}
    with ThreadPoolExecutor(16) as ex:
        list(ex.map(lambda t: tile(*t), sorted(need)))
    print('dem tiles', len(cache), flush=True)
    for i, (sid, la, ln) in enumerate(s[['Station_id', 'lat', 'lng']].values):
        fx, fy = _tile_xy(la, ln, z)
        m_per_px = 156543.03 * np.cos(np.radians(la)) / 2 ** z
        R = int(np.ceil(max(radii) / m_per_px))
        x0, y0 = int(fx * 256) - R, int(fy * 256) - R
        tx = range(x0 // 256, (x0 + 2 * R) // 256 + 1); ty = range(y0 // 256, (y0 + 2 * R) // 256 + 1)
        big = np.block([[tile(x, y) for x in tx] for y in ty])
        win = big[y0 - ty[0] * 256: y0 - ty[0] * 256 + 2 * R + 1, x0 - tx[0] * 256: x0 - tx[0] * 256 + 2 * R + 1]
        gy, gx = np.gradient(win, m_per_px)
        slope = np.degrees(np.arctan(np.hypot(gx, gy)))
        yy, xx = np.mgrid[-R:R + 1, -R:R + 1] * m_per_px
        dist = np.hypot(xx, yy)
        row = {'Station_id': sid}
        for rad in radii:
            land = (dist <= rad) & (win > 0)
            row[f'land_frac_{rad}'] = land.sum() / (dist <= rad).sum()
            row[f'elev_mean_{rad}'] = win[land].mean() if land.any() else 0
            row[f'elev_max_{rad}'] = win[land].max() if land.any() else 0
            row[f'slope_mean_{rad}'] = slope[land].mean() if land.any() else 0
        rows.append(row)
        if i % 100 == 0:
            print(f'dem {i}/{len(s)} tiles={len(cache)}', flush=True)
    pd.DataFrame(rows).to_csv(D + 'dem_features.csv', index=False)


def tiles(z=17):
    """정점 중심 3×3 타일(768px, z17 ≈ 1.2m/px → 약 900m) 이미지를 이어 붙여 저장. 판독 후 지워도 됨 (라벨만 보관)."""
    from PIL import Image
    import os
    os.makedirs(D + 'tiles', exist_ok=True)
    from concurrent.futures import ThreadPoolExecutor

    def one(args):
        key, la, ln = args
        path = f'{D}tiles/{key}.jpg'
        if os.path.exists(path):
            return
        fx, fy = _tile_xy(la, ln, z)
        cx, cy = int(fx), int(fy)
        img = Image.new('RGB', (768, 768))
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for attempt in range(3):
                    try:
                        r = requests.get(f'https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{cy + dy}/{cx + dx}',
                                         headers=UA, timeout=60)
                        r.raise_for_status(); break
                    except requests.RequestException:
                        time.sleep(5)
                img.paste(Image.open(io.BytesIO(r.content)).convert('RGB'), ((dx + 1) * 256, (dy + 1) * 256))
        # 정점 위치에 빨간 십자 표시 (판독자가 어느 지점인지 알도록)
        px, py = int((fx - cx + 1) * 256), int((fy - cy + 1) * 256)
        a = np.asarray(img).copy()
        a[max(py - 12, 0):py + 13, max(px - 1, 0):px + 2] = (255, 0, 0)
        a[max(py - 1, 0):py + 2, max(px - 12, 0):px + 13] = (255, 0, 0)
        Image.fromarray(a).save(path, quality=85)

    with ThreadPoolExecutor(12) as ex:
        list(ex.map(one, sites()[['site', 'lat', 'lng']].values))
    print('tiles done', len(os.listdir(D + 'tiles')), flush=True)


def station_sites(km=0.3):
    """판독 단위: 300m 안 정점을 한 지점(site)으로 묶음 — 같은 해변 여러 정점이 같은 영상을 받으므로. 정점별 site 열을 붙여 반환."""
    s = stations()
    lab, cent = np.empty(len(s), int), []
    for i, (la, ln) in enumerate(s[['lat', 'lng']].values):
        d = [np.hypot((la - a) * 111, (ln - b) * 111 * np.cos(np.radians(la))) for a, b in cent]
        if d and min(d) < km:
            lab[i] = int(np.argmin(d))
        else:
            cent.append((la, ln)); lab[i] = len(cent) - 1
    s['site'] = [f's{j}' for j in lab]
    return s


def sites():
    return station_sites().groupby('site', as_index=False).agg(lat=('lat', 'first'), lng=('lng', 'first'), beach=('Beach_Name', 'first'))


if __name__ == '__main__':
    globals()[sys.argv[1]]()
