CREATE TABLE IF NOT EXISTS orders (
  order_id text,
  customer_id text,
  order_status text,
  order_purchase_timestamp timestamp,
  order_approved_at timestamp,
  order_delivered_carrier_date timestamp,
  order_delivered_customer_date timestamp,
  order_estimated_delivery_date timestamp,
  PRIMARY KEY (order_id)
);

CREATE TABLE IF NOT EXISTS items (
  order_id text,
  order_item_id integer,
  product_id text,
  seller_id text,
  shipping_limit_date timestamp,
  price double precision,
  freight_value double precision,
  PRIMARY KEY (order_id,order_item_id)
);

CREATE TABLE IF NOT EXISTS reviews (
  review_id text,
  order_id text,
  review_score integer,
  review_comment_title text,
  review_comment_message text,
  review_creation_date timestamp,
  review_answer_timestamp timestamp
);

CREATE TABLE IF NOT EXISTS customers (
  customer_id text,
  customer_unique_id text,
  customer_zip_code_prefix integer,
  customer_city text,
  customer_state text,
  PRIMARY KEY (customer_id)
);

CREATE TABLE IF NOT EXISTS sellers (
  seller_id text,
  seller_zip_code_prefix integer,
  seller_city text,
  seller_state text,
  PRIMARY KEY (seller_id)
);

CREATE TABLE IF NOT EXISTS geo (
  geolocation_zip_code_prefix integer,
  geolocation_lat double precision,
  geolocation_lng double precision,
  geolocation_city text,
  geolocation_state text
);

CREATE TABLE IF NOT EXISTS products (
  product_id text,
  product_category_name text,
  product_name_lenght integer,
  product_description_lenght integer,
  product_photos_qty integer,
  product_weight_g double precision,
  product_length_cm double precision,
  product_height_cm double precision,
  product_width_cm double precision,
  PRIMARY KEY (product_id)
);

CREATE TABLE IF NOT EXISTS payments (
  order_id text,
  payment_sequential integer,
  payment_type text,
  payment_installments integer,
  payment_value double precision,
  PRIMARY KEY (order_id,payment_sequential)
);

CREATE TABLE IF NOT EXISTS translation (
  product_category_name text,
  product_category_name_english text,
  PRIMARY KEY (product_category_name)
);

CREATE INDEX IF NOT EXISTS geo_geolocation_zip_code_prefix_idx ON geo (geolocation_zip_code_prefix);

CREATE INDEX IF NOT EXISTS reviews_order_id_idx ON reviews (order_id);

CREATE INDEX IF NOT EXISTS items_seller_id_idx ON items (seller_id);

CREATE INDEX IF NOT EXISTS orders_customer_id_idx ON orders (customer_id);