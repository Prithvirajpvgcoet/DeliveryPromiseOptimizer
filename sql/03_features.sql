WITH centroids AS (SELECT geolocation_zip_code_prefix zip, avg(geolocation_lat) lat, avg(geolocation_lng) lng FROM geo GROUP BY geolocation_zip_code_prefix),
ranked AS (SELECT i.*,row_number() over(partition by order_id order by price desc, order_item_id) rn FROM items i),
basket AS (SELECT i.order_id, max(case when rn=1 then seller_id end) seller_id,
max(case when rn=1 then product_category_name end) category,count(*) n_items,count(distinct seller_id) n_sellers,sum(price) price,sum(freight_value) freight,sum(product_weight_g) weight,sum(product_length_cm*product_width_cm*product_height_cm) volume
FROM ranked i LEFT JOIN products p ON p.product_id=i.product_id GROUP BY i.order_id),
feedback AS (SELECT r.*,row_number() over(partition by order_id order by review_answer_timestamp desc,review_id desc) rn FROM reviews r)
SELECT o.order_id,o.order_purchase_timestamp purchase,o.order_delivered_customer_date delivered,o.order_estimated_delivery_date estimate,
b.seller_id,b.price,b.freight,b.n_items,b.n_sellers,b.weight,b.volume,t.product_category_name_english category,
s.seller_state,c.customer_state,sg.lat slat,sg.lng slng,cg.lat clat,cg.lng clng,r.review_score,r.review_creation_date review_date,r.review_answer_timestamp review_answer
FROM orders o JOIN basket b ON b.order_id=o.order_id JOIN customers c ON c.customer_id=o.customer_id JOIN sellers s ON s.seller_id=b.seller_id
LEFT JOIN translation t ON t.product_category_name=b.category LEFT JOIN centroids sg ON sg.zip=s.seller_zip_code_prefix
LEFT JOIN centroids cg ON cg.zip=c.customer_zip_code_prefix LEFT JOIN feedback r ON r.order_id=o.order_id AND r.rn=1
WHERE o.order_status='delivered' AND o.order_delivered_customer_date IS NOT NULL
