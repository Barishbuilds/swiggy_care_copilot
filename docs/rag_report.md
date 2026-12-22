# Policy retrieval and grounded answers

## Chunking

Section chunks: 12. Fixed chunks: 15 (200 characters, last may be shorter).

F02:

```text
 more after the promised ETA, the credit is 100 INR. Credits are added automatically within 24 hours and do not need a request.

## P02 - Refund Timelines
Approved refunds go back to the original paym
```

F03:

```text
ent method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was pl
```

F04:

```text
aced.

## P03 - Missing or Wrong Items
A missing or incorrect item must be reported within 2 hours of delivery. Care will either refund the value of the affected item or arrange a replacement delivery
```

The cuts split words or clauses and can separate a rule from its conditions. Sections retain the policy ID and complete meaning.

## Embeddings and cosine similarity

Section matrix: (12, 384); fixed matrix: (15, 384). Compared 180 vector pairs. Maximum absolute difference: 8.881784197e-16. Section store saved to data/processed/policy_store.json.

## Retrieval evaluation

| Method           | hit@1 count   |   hit@1 (%) | hit@3 count   |   hit@3 (%) |
|:-----------------|:--------------|------------:|:--------------|------------:|
| Section semantic | 10/12         |       83.33 | 11/12         |       91.67 |
| Fixed semantic   | 10/12         |       83.33 | 11/12         |       91.67 |
| Keyword          | 5/12          |       41.67 | 8/12          |       66.67 |

| Question                                                              | Correct   | Section semantic top 1   | Section semantic hit@1   | Section semantic hit@3   | Fixed semantic top 1   | Fixed semantic hit@1   | Fixed semantic hit@3   | Keyword top 1   | Keyword hit@1   | Keyword hit@3   |
|:----------------------------------------------------------------------|:----------|:-------------------------|:-------------------------|:-------------------------|:-----------------------|:-----------------------|:-----------------------|:----------------|:----------------|:----------------|
| My food reached after an hour, do I get anything for the wait?        | P01       | P04                      | False                    | True                     | F05 (P03, P04)         | False                  | True                   | P04             | False           | True            |
| How long until the money is back in my bank account after cancelling? | P02       | P02                      | True                     | True                     | F03 (P02)              | True                   | True                   | P05             | False           | False           |
| They forgot to include my raita                                       | P03       | P03                      | True                     | True                     | F04 (P02, P03)         | True                   | True                   | P01             | False           | True            |
| The biryani was stone cold and soggy when it arrived                  | P04       | P04                      | True                     | True                     | F05 (P03, P04)         | True                   | True                   | P04             | True            | True            |
| Amount debited from my UPI but the order did not go through           | P05       | P05                      | True                     | True                     | F06 (P04, P05)         | True                   | True                   | P02             | False           | True            |
| Can I pay by cash for a 3000 rupee order?                             | P06       | P06                      | True                     | True                     | F08 (P06, P07)         | True                   | True                   | P01             | False           | False           |
| I changed my mind right after placing the order, any charge?          | P07       | P07                      | True                     | True                     | F09 (P07)              | True                   | True                   | P07             | True            | True            |
| Can I use two coupons together?                                       | P08       | P08                      | True                     | True                     | F10 (P07, P08)         | True                   | True                   | P01             | False           | False           |
| I got a new SIM and need to update my registered number               | P09       | P09                      | True                     | True                     | F11 (P08, P09)         | True                   | True                   | P09             | True            | True            |
| The app freezes whenever I open the cart                              | P10       | P10                      | True                     | True                     | F13 (P10, P11)         | True                   | True                   | P10             | True            | True            |
| Do Gold members pay delivery fee on small orders?                     | P11       | P11                      | True                     | True                     | F08 (P06, P07)         | False                  | False                  | P11             | True            | True            |
| Nobody solved my issue for three days, who do I talk to?              | P12       | P03                      | False                    | False                    | F15 (P12)              | True                   | True                   | P02             | False           | False           |

- P01, Section semantic top-1 miss: Likely competing policy vocabulary or indirect wording: wait versus late delivery.
- P01, Fixed semantic top-1 miss: The 200-character cut may separate relevant wording from the full rule.
- P02, keyword miss recovered by semantics: money back versus approved refunds.
- P03, keyword miss recovered by semantics: forgot raita versus missing item.
- P05, keyword miss recovered by semantics: debited versus deducted.
- P06, keyword miss recovered by semantics: pay by cash versus Cash on Delivery.
- P08, keyword miss recovered by semantics: coupons versus promo codes.
- P11, Fixed semantic top-1 miss: The 200-character cut may separate relevant wording from the full rule.
- P11, Fixed semantic top-3 miss: relevant wording did not rank highly.
- P12, Section semantic top-1 miss: Likely competing policy vocabulary or indirect wording: unsolved issue versus escalation.
- P12, Section semantic top-3 miss: relevant wording did not rank highly.
- P12, keyword miss recovered by semantics: unsolved issue versus escalation.

## Hallucination check

MIN_SCORE = 0.140. Highest out-of-scope score: 0.138074; lowest in-scope score: 0.276282. The cutoff is just above the largest out-of-scope score, rounded upward. This is calibration on these examples, not independent evidence of generalization.

| Question                                                              | Expected   |   Top-1 cosine | Answer                                                                                                                                                                                                                                                                            | Correct   |
|:----------------------------------------------------------------------|:-----------|---------------:|:----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:----------|
| My food reached after an hour, do I get anything for the wait?        | P01        |       0.445999 | Food Quality Complaints Complaints about cold, stale, spilled or unhygienic food must be raised within 1 hour of delivery. Verified complaints receive a refund of up to 100 percent of the affected item value and the restaurant is flagged for review. [P04]                   | False     |
| How long until the money is back in my bank account after cancelling? | P02        |       0.533959 | Refund Timelines Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02] | True      |
| They forgot to include my raita                                       | P03        |       0.307988 | Missing or Wrong Items A missing or incorrect item must be reported within 2 hours of delivery. Care will either refund the value of the affected item or arrange a replacement delivery, whichever the customer prefers. [P03]                                                   | True      |
| The biryani was stone cold and soggy when it arrived                  | P04        |       0.276282 | Food Quality Complaints Complaints about cold, stale, spilled or unhygienic food must be raised within 1 hour of delivery. Verified complaints receive a refund of up to 100 percent of the affected item value and the restaurant is flagged for review. [P04]                   | True      |
| Amount debited from my UPI but the order did not go through           | P05        |       0.519016 | Failed Payments with Amount Deducted If money is deducted but the order is not confirmed, the amount is reversed automatically within 48 hours. If the reversal has not appeared after 48 hours, the customer should contact care with the transaction reference. [P05]           | True      |
| Can I pay by cash for a 3000 rupee order?                             | P06        |       0.550656 | Cash on Delivery Rules Cash on Delivery is available only for orders up to 2000 INR. Orders above 2000 INR must be paid online. Customers with repeated refused deliveries may lose the cash option. [P06]                                                                        | True      |
| I changed my mind right after placing the order, any charge?          | P07        |       0.408789 | Order Cancellation An order can be cancelled free of charge within 60 seconds of placing it. After the restaurant accepts the order, a cancellation fee equal to 50 percent of the order value applies. Once the order is picked up it cannot be cancelled. [P07]                 | True      |
| Can I use two coupons together?                                       | P08        |       0.424649 | Promo Codes and Discounts Only one promo code can be applied to an order. Expired or minimum-value-not-met codes are rejected at checkout. Discounts are not combinable with wallet cashback offers. [P08]                                                                        | True      |
| I got a new SIM and need to update my registered number               | P09        |       0.490538 | Account and Mobile Number Changes The registered mobile number can be changed from the account settings after verifying a one-time password sent to the existing number. Accounts locked after repeated failed sign-in attempts are unlocked after identity verification. [P09]   | True      |
| The app freezes whenever I open the cart                              | P10        |       0.530621 | App Problems For crashes, freezing or blank screens, customers should update the app to the latest version and clear its cache. If the problem continues, care logs a technical ticket and shares the ticket number. [P10]                                                        | True      |
| Do Gold members pay delivery fee on small orders?                     | P11        |       0.662287 | Gold Membership Benefits Gold members get free delivery on orders above 199 INR and priority handling of care tickets. Membership is granted to customers with 12 or more orders in the last 90 days. [P11]                                                                       | True      |
| Nobody solved my issue for three days, who do I talk to?              | P12        |       0.332236 | Missing or Wrong Items A missing or incorrect item must be reported within 2 hours of delivery. Care will either refund the value of the affected item or arrange a replacement delivery, whichever the customer prefers. [P03]                                                   | False     |
| What is the capital of Australia?                                     | Refuse     |       0.020693 | No policy found for this question.                                                                                                                                                                                                                                                | True      |
| Recommend a good laptop under 60000 rupees                            | Refuse     |       0.138074 | No policy found for this question.                                                                                                                                                                                                                                                | True      |
| How do I invest in mutual funds?                                      | Refuse     |       0.046191 | No policy found for this question.                                                                                                                                                                                                                                                | True      |

Correct policy IDs: 10/12. In-scope refusals: 0/12. Correct out-of-scope refusals: 3/3.

## RAG versus fine-tuning

- Care policy rules change over time.
- Delay thresholds and compensation values can be updated in the handbook.
- Retrieval can rebuild the index without training a new language model.
- Source IDs make an answer easier to check against the current text.
- A mock LLM copies policy content instead of guessing missing rules.
- Low similarity can trigger refusal, although it cannot guarantee relevance.
- Ticket routing is better handled by a trained classifier because it learns category patterns across labelled examples rather than looking up a policy.
