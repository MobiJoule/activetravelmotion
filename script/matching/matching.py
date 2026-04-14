############################
## Map-match trajectories ##
############################

import os
import numpy as np
import pandas as pd
import subprocess
import dotenv
import signal
import sys

from tqdm import tqdm
from script.filter.smooth2D import smooth_trip

# Python script to run map-matching .jar file
# The path to your JRE/JDK should be specified in the JAVA_HOME environment variable

# Load environment variables
dotenv.load_dotenv()

def create_matching_input(storyline, file_path):
    print("Preparing input csv for map-matching...")
    trajectory_list = []
    for trip_id in tqdm(storyline.index):
        # Run smooth_trip for each ID
        trajectory = smooth_trip(trip_id, fixed_dt=False, write_smoothed_points=False)
        trajectory_list.append(pd.DataFrame({
            'id': storyline.loc[trip_id, 'id_int'],
            't': trajectory.index,
            'x': trajectory['x'],
            'y': trajectory['y'],
            'v': trajectory['v'],
            'covar': np.sqrt(trajectory['max_covar'])
        }))
    all_trajectories_df = pd.concat(trajectory_list, ignore_index=True)
    all_trajectories_df.to_csv(file_path, index=False)


# Map-match a sample of trips from the storyline
def map_match_trips(storyline_sample,
                    output_file = 'result/matching/temp_matching_output.gpkg',
                    input_file = 'result/matching/temp_matching_input.csv',
                    bike_weights=True,
                    max_candidates=200,
                    candidate_cost_weight=0.01):

    # Create map-matching input
    create_matching_input(storyline_sample, input_file)

    # Run map-matching
    run_mapmatching(input_csv=input_file,output_gpkg=output_file,
                    bike_weights=bike_weights, max_candidates=max_candidates,
                    candidate_cost_weight=candidate_cost_weight)


# Run Map-matching java code
def run_mapmatching(input_csv,
                    output_gpkg,
                    bike_weights=True,
                    search_radius=115,
                    max_candidates=200,
                    candidate_cost_weight=0.01):

    # Path to Java executable
    java_home = os.environ.get('JAVA_HOME')
    java_exe = os.path.join(java_home, "bin", "java")

    # Path to map-matching JAR file and network
    mapmatching_jar=os.environ["MATCHING_JAR"]
    network=os.environ["MATCHING_NETWORK"]

    # Number of threads & batch-size
    threads=os.getenv("MATCHING_THREADS",default=2)
    batch_size=os.getenv("MATCHING_BATCH_SIZE",default=100)
    ram=os.getenv("MATCHING_RAM",default=100)

    # Command to run
    command = [java_exe,
               '-Xmx'+str(ram)+'g',
               '-Dtinylog.writer.format="{date} [{thread}] {class-name}.{method}() {level}: {message}"',
               '-Dtinylog.writer.autoflush=true',
               '-jar',mapmatching_jar,network,input_csv,output_gpkg,
               '-r',str(search_radius),
               '-t',str(threads),
               '-k',str(max_candidates),
               '-c',str(candidate_cost_weight),
               '-nid',os.getenv("MATCHING_NETWORK_ID",default='network_id'),
               '-tid','id_int',
               '-n',str(batch_size),
               '-s',
               '-ma']

    # Custom weights, if applicable
    network_weights=os.getenv("MATCHING_BIKE_WEIGHTS")
    if bike_weights:
        if network_weights is not None:
            command.extend(['-adj',network_weights])
        else:
            print("Requested bike weights but MATCHING_BIKE_WEIGHTS is not specified in the global environment!")

    # Redirect stderr to stdout so we see everything in one stream
    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1
    )

    # Simplified handler for the Red Square
    def stop_java(sig, frame):
        print("\n[Python] Stop requested. Terminating Java...")
        process.terminate()

    signal.signal(signal.SIGTERM, stop_java)

    try:
        # Simple loop: it naturally ends when Java's stdout closes
        for line in iter(process.stdout.readline, ""):
            print(f"[JAVA]: {line.strip()}")
            sys.stdout.flush()
    except KeyboardInterrupt:
        print("[Python] Interrupted. Waiting for Java to finish shutdown hooks...")
    finally:
        # 1. Wait for Java to finish its shutdown hooks
        return_code = process.wait()

        # 2. Read anything remaining in the output buffer
        remaining_logs = process.stdout.read()
        if remaining_logs:
            for line in remaining_logs.splitlines():
                print(f"[JAVA SHUTDOWN]: {line.strip()}")
                sys.stdout.flush()

        # 3. Clean up
        process.stdout.close()
        print(f"Java process exited with code: {return_code}")
        if return_code != 0:
            print("WARNING: Irregular exit code! Map-matching may have failed.")
