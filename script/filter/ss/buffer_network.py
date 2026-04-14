# Create buffered network
import os
import dotenv

dotenv.load_dotenv()

import geopandas as gpd


def process_road_network(input_path, output_path):
    # 1. Read the network
    # The CRS 32632 is UTM Zone 32N (metric), which is perfect for buffering
    print(f"Reading {input_path}...")
    gdf = gpd.read_file(input_path)

    # Ensure it is in the correct CRS if not already
    if gdf.crs is None or gdf.crs.to_epsg() != 32632:
        raise Exception("CRS doesn't make sense")

    # 2. Buffer each linestring by 10 metres
    print("Buffering lines by 10m...")
    gdf['geometry'] = gdf.buffer(10)

    # 3. Dissolve into a single polygon
    print("Dissolving into a single polygon...")
    # unary_union is more efficient for creating a single merged geometry
    dissolved_geom = gdf.geometry.union_all()

    # Put it back into a GeoSeries/GeoDataFrame to continue processing
    single_poly = gpd.GeoSeries([dissolved_geom], crs=gdf.crs)

    # 4. Round edges to a minimum radius of 2 metres
    # We do a positive buffer then a negative buffer to smooth corners
    print("Smoothing edges with 2m radius...")
    rounded_poly = single_poly.buffer(2).buffer(-2)

    # 5. Save the result
    print(f"Saving result to {output_path}...")
    rounded_poly.to_file(output_path, driver="GPKG")
    print("Done!")


if __name__ == "__main__":
    # Based on your README structure
    input_gpkg = os.environ["MATCHING_NETWORK"]
    output_gpkg = "result/gis/processed_network_boundary.gpkg"

    process_road_network(input_gpkg, output_gpkg)