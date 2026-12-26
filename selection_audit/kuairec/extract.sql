COPY (
  SELECT user_id, video_id, play_duration, video_duration,
         try_cast("timestamp" AS DOUBLE) AS "timestamp", watch_ratio
  FROM 'private/interactions_small_0000.parquet'
  ORDER BY source_row
) TO 'private/small_matrix.csv' (HEADER, DELIMITER ',');
