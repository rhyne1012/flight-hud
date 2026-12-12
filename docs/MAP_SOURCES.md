# Map tile sources

What each candidate tile source allows, as read on 2026-12-10 from the pages
linked below. `flight-replay` downloads the tiles for one flight's area once
(`flight-replay hud tiles`), keeps them in a local cache and renders them into a
video that may be published. A source is a built-in preset only if its terms
allow all three. Terms change: read them again before relying on a source,
and update this file when they change.

Any other tile service can be given as a source table in a layout
(`background = {name = ..., url = ..., attribution = ..., max_zoom = ...}`),
at the user's own responsibility for its terms.

## Built-in presets

### `eox-s2-2016`: Sentinel-2 cloudless 2016 (EOX)

- Licence: CC BY 4.0 for the 2016 mosaic. The mosaics of 2018 and later are
  CC BY-NC-SA 4.0 and are not offered.
- Caching: the EOX FAQ advises caching tiles on your own device.
- Video: allowed, including commercial use, with the attribution visibly in
  the video. Raw tiles may not be passed on as a dataset.
- Attribution (drawn on the map): "EOxCloudless https://cloudless.eox.at by
  EOX IT Services GmbH (Contains modified Copernicus Sentinel data 2016 &
  2017)".
- Resolution: 10 m imagery. The preset stops at zoom 15; closer zooms would
  only enlarge the same pixels.
- Open: a "Fair Use Policy" is mentioned for the 2016 layer but could not
  be found. The service capabilities give the year as "2016" while the
  licence page says "2016 & 2017"; the licence page is followed.
- Pages: https://cloudless.eox.at/documentation/license,
  https://cloudless.eox.at/documentation/faq,
  https://tiles.maps.eox.at/wmts/1.0.0/WMTSCapabilities.xml

### `nlsc-emap`, `nlsc-emap-contours`: Taiwan e-Map open data (NLSC)

- Layers `EMAP6_OPENDATA` (no contours) and `EMAP5_OPENDATA` (with contours)
  of the National Land Surveying and Mapping Center, Taiwan only.
- Licence: Open Government Data License, version 1.0 (政府資料開放授權條款
  第1版): any use, including commercial, with attribution; compatible with
  CC BY 4.0.
- Attribution: the licence asks for the provider, the year and the data
  name, plus the licence and its link; a CC BY 4.0 style credit is accepted.
  The preset's credit names the provider, the data and the licence; add the
  year if a publication needs it.
- Resolution: up to zoom 15 (about 1:18,000).
- Pages: https://data.gov.tw/license, https://data.gov.tw/dataset/17214,
  https://wmts.nlsc.gov.tw/wmts?SERVICE=WMTS&REQUEST=GetCapabilities

## Not offered

- **OpenStreetMap standard tiles** (tile.openstreetmap.org). The OSMF tile
  usage policy counts any pre-emptive fetching of tiles a user is not
  viewing as bulk downloading and does not permit offline use. Downloading a
  flight's area before rendering is exactly that. OpenStreetMap data itself
  (ODbL) can be used through other tile services that allow it.
  https://operations.osmfoundation.org/policies/tiles/
- **NLSC aerial photographs and the full e-Map** (`PHOTO2`, `PHOTO_MIX`,
  `EMAP`, up to zoom 19). Free to view without application, but not open
  data: the supply table describes the WMTS for non-value-added use, and
  whether frames may be published in a video is not stated. Usable only with
  NLSC's permission.
- **NASA GIBS.** The finest layers (HLS, 30 m, zoom 12) show a 1–3 km flight
  as a few dozen pixels and are daily scenes, not cloud-free mosaics. The
  data use policy pages could not be read.
- **Google Maps and Google satellite imagery** (checked 2026-12-10, the
  user asked). The Map Tiles API policies forbid pre-fetching, bulk
  downloading and offline use, allow caching only as the service terms
  permit, and allow videos only as promotional clips of up to 30 s. Google's
  geo guidelines allow screenshots made in Google's own products in
  educational or entertainment online videos with attribution, which does
  not cover software that downloads tiles. Tile URLs fetched without the API
  are not an option. The Google Maps Platform Terms and Service Specific
  Terms pages could not be read.
  https://developers.google.com/maps/documentation/tile/policies,
  https://about.google/brand-resource-center/products-and-services/geo-guidelines/
- **Esri World Imagery.** Not openly licensed; its terms exclude exporting
  tiles for offline use.
- **OpenAerialMap.** CC BY 4.0, but coverage is patchy and tiles are per
  image.

No openly licensed, worldwide imagery finer than about 10 m was found.
