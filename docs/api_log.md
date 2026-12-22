# API request log

## Start command

```powershell
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

GET /health: HTTP 200, 1.818 ms

```json
{
  "status": "ok",
  "model_version": "v2"
}
```

## POST /predict-risk

HTTP 200; 217.448 ms.

Request:

```json
{
  "order_id": "ORD000186",
  "customer_id": "C0056",
  "order_date": "2026-01-08",
  "order_hour": 20,
  "city": "Coimbatore",
  "city_tier": "Tier-2",
  "cuisine_category": "South Indian",
  "membership_level": "Gold",
  "payment_mode": "Cash on Delivery",
  "weather": "Clear",
  "items_count": 8,
  "order_value_inr": 318,
  "delivery_distance_km": 4.0,
  "promised_eta_min": 40,
  "actual_delivery_min": 55,
  "restaurant_rating": 4.6,
  "customer_age": 26.0,
  "customer_tenure_days": 789,
  "orders_last_90d": 20,
  "avg_order_value_inr": 218,
  "is_high_value_order": false
}
```

Response:

```json
{
  "risk_probability": 0.04689878970384598,
  "threshold": 0.2,
  "flag": false
}
```

## POST /predict-risk

HTTP 200; 16.177 ms.

Request:

```json
{
  "order_id": "ORD002647",
  "customer_id": "C0049",
  "order_date": "2026-02-20",
  "order_hour": 21,
  "city": "Delhi",
  "city_tier": "Metro",
  "cuisine_category": "Biryani",
  "membership_level": "Gold",
  "payment_mode": "UPI",
  "weather": "Clear",
  "items_count": 7,
  "order_value_inr": 230,
  "delivery_distance_km": 1.8,
  "promised_eta_min": 24,
  "actual_delivery_min": 40,
  "restaurant_rating": 3.8,
  "customer_age": 28.0,
  "customer_tenure_days": 788,
  "orders_last_90d": 13,
  "avg_order_value_inr": 285,
  "is_high_value_order": false
}
```

Response:

```json
{
  "risk_probability": 0.1529841274023056,
  "threshold": 0.2,
  "flag": false
}
```

## POST /predict-risk

HTTP 422; 20.592 ms.

Request:

```json
{
  "order_id": "ORD000186",
  "customer_id": "C0056",
  "order_date": "2026-01-08",
  "order_hour": 20,
  "city": "Coimbatore",
  "city_tier": "Tier-2",
  "cuisine_category": "South Indian",
  "membership_level": "Gold",
  "payment_mode": "Cash on Delivery",
  "weather": "Clear",
  "items_count": 8,
  "order_value_inr": 318,
  "delivery_distance_km": 4.0,
  "promised_eta_min": 0,
  "actual_delivery_min": 55,
  "restaurant_rating": 4.6,
  "customer_age": 26.0,
  "customer_tenure_days": 789,
  "orders_last_90d": 20,
  "avg_order_value_inr": 218,
  "is_high_value_order": false
}
```

Response:

```json
{
  "detail": [
    {
      "type": "greater_than",
      "loc": [
        "body",
        "promised_eta_min"
      ],
      "msg": "Input should be greater than 0",
      "input": 0,
      "ctx": {
        "gt": 0
      }
    }
  ]
}
```

## POST /triage

HTTP 200; 22699.138 ms.

Request:

```json
{
  "text": "My order is very late"
}
```

Response:

```json
{
  "category": "late_delivery",
  "confidence": 0.991736114025116
}
```

## POST /triage

HTTP 200; 11.130 ms.

Request:

```json
{
  "text": "I received the wrong dish"
}
```

Response:

```json
{
  "category": "wrong_or_missing_item",
  "confidence": 0.9858365058898926
}
```

## POST /triage

HTTP 422; 29.942 ms.

Request:

```json
{
  "text": "   "
}
```

Response:

```json
{
  "detail": [
    {
      "type": "value_error",
      "loc": [
        "body",
        "text"
      ],
      "msg": "Value error, Text must not be blank.",
      "input": "   ",
      "ctx": {
        "error": {}
      }
    }
  ]
}
```

## POST /ask

HTTP 200; 143.544 ms.

Request:

```json
{
  "message": "Order ORD000266 was very late",
  "session_id": "care-demo"
}
```

Response:

```json
{
  "answer": "Order ORD000266 has a delay of 104 minutes. The compensation is INR 100. [P01]",
  "trace": [
    {
      "thought": "An order ID needs to be checked first.",
      "action": "get_order_details",
      "action_input": "ORD000266",
      "observation": {
        "order_id": "ORD000266",
        "city": "Bengaluru",
        "payment_mode": "UPI",
        "promised_eta_min": 30,
        "actual_delivery_min": 134,
        "order_value_inr": 406,
        "membership_level": "Gold",
        "delay_min": 104
      }
    },
    {
      "thought": "Check the P01 delay rule.",
      "action": "check_delay_compensation",
      "action_input": "ORD000266",
      "observation": {
        "order_id": "ORD000266",
        "delay_min": 104,
        "compensation_inr": 100,
        "policy_id": "P01"
      }
    },
    {
      "thought": "Check refund risk for care review.",
      "action": "predict_refund_risk",
      "action_input": "ORD000266",
      "observation": {
        "order_id": "ORD000266",
        "risk_probability": 0.8274029493331909,
        "flag": true
      }
    }
  ],
  "perceived": {
    "text": "Order ORD000266 was very late",
    "order_id": "ORD000266",
    "category": "late_delivery",
    "confidence": 0.7807366847991943
  },
  "recalled_turns": [],
  "buffer_tokens": 19,
  "older_turns_dropped": false
}
```

## POST /ask

HTTP 200; 320.844 ms.

Request:

```json
{
  "message": "Will I get compensation?",
  "session_id": "care-demo"
}
```

Response:

```json
{
  "answer": "Order ORD000266 has a delay of 104 minutes. The compensation is INR 100. [P01]",
  "trace": [
    {
      "thought": "An order ID needs to be checked first.",
      "action": "get_order_details",
      "action_input": "ORD000266",
      "observation": {
        "order_id": "ORD000266",
        "city": "Bengaluru",
        "payment_mode": "UPI",
        "promised_eta_min": 30,
        "actual_delivery_min": 134,
        "order_value_inr": 406,
        "membership_level": "Gold",
        "delay_min": 104
      }
    },
    {
      "thought": "Check the P01 delay rule.",
      "action": "check_delay_compensation",
      "action_input": "ORD000266",
      "observation": {
        "order_id": "ORD000266",
        "delay_min": 104,
        "compensation_inr": 100,
        "policy_id": "P01"
      }
    },
    {
      "thought": "Check refund risk for care review.",
      "action": "predict_refund_risk",
      "action_input": "ORD000266",
      "observation": {
        "order_id": "ORD000266",
        "risk_probability": 0.8274029493331909,
        "flag": true
      }
    },
    {
      "thought": "The message also asks about policy.",
      "action": "search_policy",
      "action_input": "Will I get compensation?",
      "observation": {
        "results": [
          {
            "id": "P01",
            "text": "## P01 - Late Delivery Compensation\nWhen an order arrives 30 minutes or more after the promised ETA, the customer receives a 50 INR wallet credit. When it arrives 60 minutes or more after the promised ETA, the credit is 100 INR. Credits are added automatically within 24 hours and do not need a request.\n\n",
            "policy_ids": [
              "P01"
            ],
            "score": 0.2680398282874581
          },
          {
            "id": "P12",
            "text": "## P12 - Escalation\nA ticket that stays unresolved for 48 hours is escalated to a senior care executive, who must respond within 24 hours. Orders flagged as high refund risk are reviewed by a human before any automatic rejection.\n",
            "policy_ids": [
              "P12"
            ],
            "score": 0.242628304873513
          },
          {
            "id": "P04",
            "text": "## P04 - Food Quality Complaints\nComplaints about cold, stale, spilled or unhygienic food must be raised within 1 hour of delivery. Verified complaints receive a refund of up to 100 percent of the affected item value and the restaurant is flagged for review.\n\n",
            "policy_ids": [
              "P04"
            ],
            "score": 0.20276796247371542
          }
        ]
      }
    }
  ],
  "perceived": {
    "text": "Will I get compensation?",
    "order_id": null,
    "category": "refund_status",
    "confidence": 0.6784166097640991
  },
  "recalled_turns": [
    {
      "turn": 1,
      "text": "Order ORD000266 was very late",
      "score": 0.05840764266995805
    }
  ],
  "buffer_tokens": 37,
  "older_turns_dropped": false
}
```

## POST /ask

HTTP 422; 2.151 ms.

Request:

```json
{
  "message": "",
  "session_id": "care-demo"
}
```

Response:

```json
{
  "detail": [
    {
      "type": "string_too_short",
      "loc": [
        "body",
        "message"
      ],
      "msg": "String should have at least 1 character",
      "input": "",
      "ctx": {
        "min_length": 1
      }
    }
  ]
}
```

## Batch versus real-time

| Mode                |   Orders |    Total ms |   Per order ms |
|:--------------------|---------:|------------:|---------------:|
| 100 real-time calls |      100 | 1171.864300 |      11.718643 |
| One batch call      |     4000 |  146.105400 |       0.036526 |

Mean of 100 predict_one calls: 11.718643 ms. One predict_batch call: 146.105400 ms, including CSV I/O. The model was warmed before timing.

20-order in-memory maximum difference: 0. CSV maximum difference: 2.59769439293e-09.

Use real-time inference when a customer asks about a single order.  
It gives the risk score without waiting for the nightly batch.  
Use batch inference to prepare a nightly list of risky orders for human review.  
Batching processes all orders together and avoids repeated feature preparation.
