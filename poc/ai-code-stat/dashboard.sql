-- AI 代码占比：部门 x 周
SELECT coalesce(u.dept, '未知')                                            AS dept,
       date_trunc('week', m.merged_at)                                     AS week,
       sum(m.ai_lines)                                                     AS ai_lines,
       sum(m.total_lines)                                                  AS total_lines,
       round(100.0 * sum(m.ai_lines) / nullif(sum(m.total_lines), 0), 1)   AS ai_pct
FROM mr_stats m
LEFT JOIN user_dept u ON u.email = m.author_email
GROUP BY 1, 2
ORDER BY 2 DESC, 1;

-- AI 代码占比：个人（近 30 天）
SELECT m.author_email,
       sum(m.ai_lines)                                                     AS ai_lines,
       sum(m.total_lines)                                                  AS total_lines,
       round(100.0 * sum(m.ai_lines) / nullif(sum(m.total_lines), 0), 1)   AS ai_pct
FROM mr_stats m
WHERE m.merged_at > now() - interval '30 days'
GROUP BY 1
ORDER BY ai_pct DESC NULLS LAST;

-- Qwen Code 渗透率（近 30 天）：有 AI 上报的提交人 / 全部提交人
SELECT round(100.0 * count(DISTINCT m.author_email) FILTER (
           WHERE EXISTS (SELECT 1 FROM ai_line_fp f
                         WHERE f.user_email = m.author_email AND f.ts > now() - interval '30 days'))
       / nullif(count(DISTINCT m.author_email), 0), 1)                     AS adoption_pct
FROM mr_stats m
WHERE m.merged_at > now() - interval '30 days';
