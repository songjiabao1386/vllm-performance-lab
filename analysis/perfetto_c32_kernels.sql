SELECT name,count(*) AS calls,sum(dur)/1e6 AS total_ms,
      100.0*sum(dur)/(SELECT sum(dur) FROM slice WHERE category='kernel'
      AND dur>0) AS pct FROM slice WHERE category='kernel' AND dur>0
      GROUP BY name ORDER BY sum(dur) DESC LIMIT 8;
