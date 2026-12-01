"""Load the Gaston uploads, reproject everything to NC State Plane feet (EPSG:2264), save as parquet for speed."""
import sys, pandas as pd, geopandas as gpd, pyogrio
R = sys.argv[1]; OUT = sys.argv[2]
def rd(path):
    layer = pyogrio.list_layers(path)[0][0]
    return gpd.read_file(path, layer=layer, engine="pyogrio")
parcels = pd.concat([rd(f"{R}/gaston_parcels_part1of2/gaston_parcels_part1of2.gpkg"),
                     rd(f"{R}/gaston_parcels_part2of2/gaston_parcels_part2of2.gpkg")], ignore_index=True)
bld = pd.concat([rd(f"{R}/gaston_building_outlines_part1of2/gaston_building_outlines_part1of2.gpkg"),
                 rd(f"{R}/gaston_building_outlines_part2of2/gaston_building_outlines_part2of2.gpkg")], ignore_index=True)
layers = dict(parcels=parcels, buildings=bld,
              address=rd(f"{R}/gaston_address_points/gaston_address_points.gpkg"),
              blocks=rd(f"{R}/gaston_census_blocks_2020/gaston_census_blocks_2020.gpkg"),
              fema=rd(f"{R}/gaston_fema_nfhl_flood_hazard_areas/gaston_fema_nfhl_flood_hazard_areas.gpkg"),
              floodacres=rd(f"{R}/gaston_parcel_flood_acres/gaston_parcel_flood_acres.gpkg"))
for k, g in layers.items():
    g = gpd.GeoDataFrame(g, geometry="geometry", crs=g.crs)
    print(k, len(g), g.crs.to_epsg(), "null geom:", int(g.geometry.isna().sum()), "invalid:", int((~g.geometry.is_valid).sum()))
    g = g[g.geometry.notna()].to_crs(2264)
    g.to_parquet(f"{OUT}/{k}.parquet")
