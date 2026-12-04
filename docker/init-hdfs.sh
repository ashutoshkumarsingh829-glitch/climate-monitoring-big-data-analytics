#!/usr/bin/env sh
set -eu

HDFS_CLI="${HADOOP_HOME:-/opt/hadoop}/bin/hdfs"

"$HDFS_CLI" dfs -mkdir -p \
  /climate/raw \
  /climate/processed \
  /climate/analytics \
  /climate/predictions

"$HDFS_CLI" dfs -ls /climate
