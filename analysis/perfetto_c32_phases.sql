SELECT name,count(*) AS calls,avg(dur)/1e6 AS avg_ms
      FROM slice WHERE category='gpu_user_annotation'
      AND name GLOB 'execute_context*' GROUP BY name ORDER BY avg(dur) DESC;
