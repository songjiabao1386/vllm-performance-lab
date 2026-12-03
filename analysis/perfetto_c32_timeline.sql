SELECT name,
      (ts-(SELECT min(ts) FROM slice WHERE category='gpu_user_annotation'
      AND name GLOB 'execute_context*'))/1e6 AS start_ms, dur/1e6 AS dur_ms
      FROM slice WHERE category='gpu_user_annotation'
      AND name GLOB 'execute_context*' ORDER BY ts;
