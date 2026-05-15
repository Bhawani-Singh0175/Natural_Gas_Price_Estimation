from Nat_Gas_Pricer import estimate_price


def price_storage_contract(
    injection_dates,
    withdrawal_dates,
    injection_rate,
    withdrawal_rate,
    max_storage_volume,
    storage_cost_per_day
):
    """
    Price a natural gas storage contract.

    Contract value =
        revenue from selling gas
        - cost of buying gas
        - storage costs

    Assumptions:
    - Interest rates are zero
    - No transport delay
    - No weekends/holidays adjustment
    - Prices are estimated using Nat_Gas_Pricer.py
    """

    events = []

    # Add injection events
    for date in injection_dates:
        events.append(("inject", date))

    # Add withdrawal events
    for date in withdrawal_dates:
        events.append(("withdraw", date))

    # Sort events by date
    events.sort(key=lambda x: x[1])

    stored_volume = 0
    contract_value = 0
    last_date = None

    for event_type, date in events:

        # Get estimated gas price from Task 1 model
        price = estimate_price(date)

        # Storage cost calculation
        if last_date is not None:
            days_stored = (date - last_date).days

            storage_cost = (
                stored_volume
                * storage_cost_per_day
                * days_stored
            )

            contract_value -= storage_cost

        # Injection logic
        if event_type == "inject":

            volume = min(
                injection_rate,
                max_storage_volume - stored_volume
            )

            purchase_cost = volume * price

            contract_value -= purchase_cost

            stored_volume += volume

        # Withdrawal logic
        elif event_type == "withdraw":

            volume = min(
                withdrawal_rate,
                stored_volume
            )

            sale_revenue = volume * price

            contract_value += sale_revenue

            stored_volume -= volume

        last_date = date

    return round(contract_value, 2)


# ─────────────────────────────────────────────────────────────
# Demo / Testing
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":

    import pandas as pd

    injection_dates = [
        pd.to_datetime("2024-06-30"),
        pd.to_datetime("2024-07-31")
    ]

    withdrawal_dates = [
        pd.to_datetime("2024-12-31"),
        pd.to_datetime("2025-01-31")
    ]

    contract_value = price_storage_contract(
        injection_dates=injection_dates,
        withdrawal_dates=withdrawal_dates,
        injection_rate=1000000,
        withdrawal_rate=1000000,
        max_storage_volume=2000000,
        storage_cost_per_day=0.01
    )

    print("\n==========================================")
    print(" Natural Gas Storage Contract Valuation")
    print("==========================================")
    print(f" Contract Value : ${contract_value:,.2f}")
    print("==========================================\n")