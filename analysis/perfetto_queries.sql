-- All durations in Perfetto slice are nanoseconds. Run each statement in UI,
-- or: trace_processor_shell.exe query -f analysis/perfetto_queries.sql TRACE
SELECT category,count(*) AS events,round(sum(dur)/1e6,3) AS sum_ms
FROM slice WHERE dur>0 GROUP BY category ORDER BY events DESC;

SELECT name,count(*) AS calls,round(sum(dur)/1e6,3) AS total_ms
FROM slice WHERE category='kernel' AND dur>0
GROUP BY name ORDER BY sum(dur) DESC LIMIT 12;

-- GPU markers only: CPU markers cover the same iterations and must not be added.
SELECT name,count(*) AS calls,round(avg(dur)/1e6,6) AS avg_ms
FROM slice WHERE category='gpu_user_annotation'
AND name GLOB 'execute_context*' GROUP BY name ORDER BY name;

SELECT name,severity,value FROM stats WHERE value>0
AND severity IN ('error','data_loss') ORDER BY value DESC;
