"""
Polish Payroll & Fiscal Burden Simulator.

Models monthly and year-to-date (YTD) statutory deductions, progressive PIT
thresholds, employer total cost of ownership (TCO), and IP-related tax-deductible
cost (50% KUP) sensitivity scenarios under Polish labor regulations.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import Any, Final

import yaml
from pydantic import BaseModel
from tabulate import tabulate

# --- Statutory Payroll Constants (PL) ---
PENSION_RATE: Final = 0.0976
DISABILITY_RATE: Final = 0.0150
SICKNESS_RATE: Final = 0.0245

HEALTH_INSURANCE_RATE: Final = 0.09
WORK_EXPENSES_DEDUCTION: Final = 250.0
IP_COST_DEDUCTION_RATE: Final = 0.5
PPE_CONTRIBUTION_RATE: Final = 0.035
DEFAULT_MEDICAL_CARE_COST: Final = 51.6
TAX_MONTHLY_ALLOWANCE: Final = 300.0

ANNUAL_TAX_THRESHOLD: Final = 120_000.0
LOWER_TAX_RATE: Final = 0.12
HIGHER_TAX_RATE: Final = 0.32

EMPLOYER_PENSION_RATE: Final = 0.0976
EMPLOYER_DISABILITY_RATE: Final = 0.0650
EMPLOYER_ACCIDENT_RATE: Final = 0.0167
EMPLOYER_FP_RATE: Final = 0.0245
EMPLOYER_FGSP_RATE: Final = 0.0010

# --- Utilization & Costing Constants ---
MONTHS_IN_YEAR: Final = 12
ANNUAL_BILLABLE_HOURS_ADJUSTED: Final = 1792  # 250 working days - 26 PTO days = 1792h/yr
MONTHLY_STANDARD_HOURS: Final = 168.0  # 21 working days * 8h

DEFAULT_CONFIG_PATH: Final = Path("data/monthly_params.yaml")
DEFAULT_MONTHS: Final = (
    "Styczeń",
    "Luty",
    "Marzec",
    "Kwiecień",
    "Maj",
    "Czerwiec",
    "Lipiec",
    "Sierpień",
    "Wrzesień",
    "Październik",
    "Listopad",
    "Grudzień",
)


def round_to_cents(value: float) -> float:
    return float(Decimal(str(value)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def round_to_pln(value: float) -> int:
    return int(Decimal(str(value)).quantize(Decimal("1"), rounding=ROUND_HALF_UP))


def generate_default_config(path: Path) -> None:
    """Generates a 12-month YAML template with blank lines between months."""
    path.parent.mkdir(parents=True, exist_ok=True)
    template = [
        {
            "name": month,
            "base_salary": 0.0,
            "honorarium": 0.0,
            "sick_pay": 0.0,
            "remote_work_allowance": 0.0,
            "medical_care_cost": DEFAULT_MEDICAL_CARE_COST,
            "bonus": 0.0,
            "my_benefit": 0.0,
            "lunch_card": 0.0,
        }
        for month in DEFAULT_MONTHS
    ]
    blocks = [
        yaml.safe_dump([entry], sort_keys=False, allow_unicode=True)
        for entry in template
    ]
    path.write_text("\n".join(blocks), encoding="utf-8")


class MonthlyPayrollConfig(BaseModel):
    """Input schedule for a single payroll period loaded from YAML."""

    name: str
    base_salary: float
    honorarium: float = 0.0
    sick_pay: float = 0.0
    remote_work_allowance: float = 0.0
    medical_care_cost: float = DEFAULT_MEDICAL_CARE_COST
    bonus: float = 0.0
    my_benefit: float = 0.0
    lunch_card: float = 0.0


class MonthlyPayrollRecord(MonthlyPayrollConfig):
    """Single period payroll record with computed statutory deductions and YTD totals."""

    lunch_card_gross_up: float = 0.0

    ppe_contribution: float = 0.0
    social_security_contribution: float = 0.0
    health_insurance_contribution: float = 0.0
    total_monthly_income: float = 0.0
    income_tax: int = 0
    net_income: float = 0.0

    cumulative_income_from_year_start: float = 0.0
    cumulative_ppe_from_year_start: float = 0.0
    cumulative_income_tax_from_year_start: int = 0
    cumulative_net_income_from_year_start: float = 0.0

    employer_zus_contribution: float = 0.0
    employer_total_cost: float = 0.0

    @classmethod
    def from_config(cls, config: MonthlyPayrollConfig) -> "MonthlyPayrollRecord":
        return cls.model_validate(config, from_attributes=True)

    def model_post_init(self, _context: Any, /) -> None:
        self.recalculate_monthly_fields()

    @property
    def _zus_base(self) -> float:
        return (
                self.base_salary
                + self.honorarium
                + self.bonus
                + self.lunch_card_gross_up
                + self.medical_care_cost
        )

    @staticmethod
    def _calculate_zus(income: float) -> float:
        pension = round_to_cents(income * PENSION_RATE)
        disability = round_to_cents(income * DISABILITY_RATE)
        sickness = round_to_cents(income * SICKNESS_RATE)
        return round_to_cents(pension + disability + sickness)

    @staticmethod
    def _calculate_employer_zus(income: float) -> float:
        pension = round_to_cents(income * EMPLOYER_PENSION_RATE)
        disability = round_to_cents(income * EMPLOYER_DISABILITY_RATE)
        accident = round_to_cents(income * EMPLOYER_ACCIDENT_RATE)
        fp = round_to_cents(income * EMPLOYER_FP_RATE)
        fgsp = round_to_cents(income * EMPLOYER_FGSP_RATE)
        return round_to_cents(pension + disability + accident + fp + fgsp)

    def recalculate_monthly_fields(self) -> None:
        self.ppe_contribution = round_to_cents(self._zus_base * PPE_CONTRIBUTION_RATE)
        self.social_security_contribution = self._calculate_zus(self._zus_base)
        self.employer_zus_contribution = self._calculate_employer_zus(self._zus_base)

        health_base = self._zus_base + self.sick_pay - self.social_security_contribution
        self.health_insurance_contribution = round_to_cents(health_base * HEALTH_INSURANCE_RATE)

        self.total_monthly_income = self._calculate_total_income()
        self.employer_total_cost = round_to_cents(
            self.base_salary
            + self.honorarium
            + self.bonus
            + self.lunch_card_gross_up
            + self.sick_pay
            + self.remote_work_allowance
            + self.medical_care_cost
            + self.my_benefit
            + self.lunch_card
            + self.ppe_contribution
            + self.employer_zus_contribution
        )

    def calculate_net_income(self) -> None:
        self.net_income = round_to_cents(
            self.base_salary
            + self.honorarium
            + self.bonus
            + self.lunch_card_gross_up
            + self.remote_work_allowance
            + self.sick_pay
            - self.social_security_contribution
            - self.health_insurance_contribution
            - self.income_tax
        )

    def _calculate_total_income(self) -> float:
        base_gross = (
                self.base_salary
                + self.bonus
                + self.lunch_card_gross_up
                + self.medical_care_cost
        )
        base_zus = self._calculate_zus(base_gross)
        taxable_base = round_to_cents(
            self.base_salary
            + self.bonus
            + self.lunch_card_gross_up
            - WORK_EXPENSES_DEDUCTION
            - base_zus
        )

        honorarium_zus = self._calculate_zus(self.honorarium)
        honorarium_kup = (self.honorarium - honorarium_zus) * IP_COST_DEDUCTION_RATE
        taxable_honorarium = round_to_cents(self.honorarium - honorarium_kup - honorarium_zus)

        return round_to_cents(
            taxable_base
            + taxable_honorarium
            + self.sick_pay
            + self.ppe_contribution
            + self.medical_care_cost
            + self.my_benefit
            + self.lunch_card
        )


@dataclass(frozen=True)
class FiscalYearSummary:
    """Aggregated fiscal year metrics, tax wedge, and marginal component breakdown."""

    total_cash_disbursed: float
    total_cafeteria_benefit: float
    total_meal_allowance: float
    total_ppe_capital: float
    total_net_liquid_package: float
    total_net_package_with_ppe: float
    total_employer_tco: float
    total_variable_bonus: float
    total_employee_zus: float
    total_health_insurance: float
    total_pit: int
    total_employer_zus: float
    total_statutory_burden: float
    ip_deduction_share_pct: float
    variable_bonus_share_pct: float
    marginal_pit_rate: float
    effective_pit_rate_pct: float
    base_compensation_net: float
    variable_bonus_net: float
    cafeteria_benefit_net: float
    meal_allowance_net: float
    ppe_capital_net: float
    avg_monthly_tco: float
    implied_hourly_cost_adjusted: float
    implied_hourly_cost_raw: float


class FiscalYearAggregator:
    """Processes a sequence of monthly payroll records to compute progressive taxes and YTD metrics."""

    def __init__(self, records: list[MonthlyPayrollRecord]) -> None:
        self.records = records
        self._process_year()

    @property
    def total_net_liquid_package(self) -> float:
        return round_to_cents(
            sum(r.net_income + r.my_benefit + r.lunch_card for r in self.records)
        )

    def _process_year(self) -> None:
        ytd_income = 0.0
        ytd_ppe = 0.0
        ytd_tax = 0
        ytd_net = 0.0

        for record in self.records:
            if record.lunch_card > 0:
                record.lunch_card_gross_up = self._find_exact_lunch_gross_up(record, ytd_income)
                record.recalculate_monthly_fields()

            record.income_tax = self._compute_month_tax(record.total_monthly_income, ytd_income)
            record.calculate_net_income()

            ytd_income = round_to_cents(ytd_income + record.total_monthly_income)
            ytd_ppe = round_to_cents(ytd_ppe + record.ppe_contribution)
            ytd_tax += record.income_tax
            ytd_net = round_to_cents(ytd_net + record.net_income)

            record.cumulative_income_from_year_start = ytd_income
            record.cumulative_ppe_from_year_start = ytd_ppe
            record.cumulative_income_tax_from_year_start = ytd_tax
            record.cumulative_net_income_from_year_start = ytd_net

    @staticmethod
    def _compute_month_tax(monthly_income: float, prev_ytd_income: float) -> int:
        current_ytd_income = round_to_cents(prev_ytd_income + monthly_income)
        monthly_tax_base = round_to_pln(monthly_income)

        if current_ytd_income <= ANNUAL_TAX_THRESHOLD:
            raw_tax = monthly_tax_base * LOWER_TAX_RATE
        elif prev_ytd_income >= ANNUAL_TAX_THRESHOLD:
            raw_tax = monthly_tax_base * HIGHER_TAX_RATE
        else:
            lower_part = round_to_pln(ANNUAL_TAX_THRESHOLD - prev_ytd_income)
            higher_part = monthly_tax_base - lower_part
            raw_tax = (lower_part * LOWER_TAX_RATE) + (higher_part * HIGHER_TAX_RATE)

        return round_to_pln(max(raw_tax - TAX_MONTHLY_ALLOWANCE, 0.0))

    def _evaluate_net_income(self, record: MonthlyPayrollRecord, prev_ytd_income: float) -> float:
        record.recalculate_monthly_fields()
        record.income_tax = self._compute_month_tax(record.total_monthly_income, prev_ytd_income)
        record.calculate_net_income()
        return record.net_income

    def _find_exact_lunch_gross_up(
            self, record: MonthlyPayrollRecord, prev_ytd_income: float
    ) -> float:
        base_case = record.model_copy(update={"lunch_card": 0.0, "lunch_card_gross_up": 0.0})
        target_net = self._evaluate_net_income(base_case, prev_ytd_income)

        low = 0
        high = int(record.lunch_card * 100)
        best_cents = high
        candidate = record.model_copy()

        while low <= high:
            mid = (low + high) // 2
            candidate.lunch_card_gross_up = mid / 100.0
            if self._evaluate_net_income(candidate, prev_ytd_income) >= target_net:
                best_cents = mid
                high = mid - 1
            else:
                low = mid + 1

        return best_cents / 100.0

    def get_summary(self) -> FiscalYearSummary:
        months_count = len(self.records)
        total_cash = sum(r.net_income for r in self.records)
        total_cafeteria = sum(r.my_benefit for r in self.records)
        total_meal = sum(r.lunch_card for r in self.records)
        total_ppe = sum(r.ppe_contribution for r in self.records)
        total_liquid = self.total_net_liquid_package
        total_tco = sum(r.employer_total_cost for r in self.records)

        total_employee_zus = round_to_cents(
            sum(r.social_security_contribution for r in self.records)
        )
        total_health_insurance = round_to_cents(
            sum(r.health_insurance_contribution for r in self.records)
        )
        total_pit = sum(r.income_tax for r in self.records)
        total_employer_zus = round_to_cents(
            sum(r.employer_zus_contribution for r in self.records)
        )
        total_statutory_burden = round_to_cents(
            total_employee_zus + total_health_insurance + total_pit + total_employer_zus
        )

        total_taxable_base = sum(r.total_monthly_income for r in self.records)
        total_honorarium = sum(r.honorarium for r in self.records)
        total_salary_pool = sum(r.base_salary + r.honorarium for r in self.records)
        total_bonus = sum(r.bonus for r in self.records)

        ip_share_pct = (total_honorarium / total_salary_pool * 100) if total_salary_pool else 0.0
        bonus_share_pct = (total_bonus / total_salary_pool * 100) if total_salary_pool else 0.0

        final_ytd_income = (
            self.records[-1].cumulative_income_from_year_start if self.records else 0.0
        )
        marginal_pit = (
            HIGHER_TAX_RATE if final_ytd_income > ANNUAL_TAX_THRESHOLD else LOWER_TAX_RATE
        )
        zus_rate = PENSION_RATE + DISABILITY_RATE + SICKNESS_RATE
        bonus_net_factor = (1.0 - zus_rate) * (1.0 - HEALTH_INSURANCE_RATE - marginal_pit)

        cafeteria_net = round_to_cents(total_cafeteria * (1.0 - marginal_pit))
        meal_net = round_to_cents(total_meal)
        ppe_net = round_to_cents(total_ppe * (1.0 - marginal_pit))
        bonus_net = round_to_cents(total_bonus * bonus_net_factor)

        total_package_with_ppe = round_to_cents(total_liquid + total_ppe)
        base_net = round_to_cents(
            total_package_with_ppe - (cafeteria_net + meal_net + ppe_net + bonus_net)
        )

        effective_pit_pct = (total_pit / total_taxable_base * 100) if total_taxable_base else 0.0
        effective_tax_wedge_pct = (
            ((total_tco - total_package_with_ppe) / total_tco * 100) if total_tco else 0.0
        )

        avg_monthly_tco = total_tco / months_count if months_count else 0.0
        implied_hourly_adjusted = avg_monthly_tco / (
                ANNUAL_BILLABLE_HOURS_ADJUSTED / MONTHS_IN_YEAR
        )
        implied_hourly_raw = avg_monthly_tco / MONTHLY_STANDARD_HOURS

        return FiscalYearSummary(
            total_cash_disbursed=total_cash,
            total_cafeteria_benefit=total_cafeteria,
            total_meal_allowance=total_meal,
            total_ppe_capital=total_ppe,
            total_net_liquid_package=total_liquid,
            total_net_package_with_ppe=total_package_with_ppe,
            total_employer_tco=total_tco,
            total_variable_bonus=total_bonus,
            total_employee_zus=total_employee_zus,
            total_health_insurance=total_health_insurance,
            total_pit=total_pit,
            total_employer_zus=total_employer_zus,
            total_statutory_burden=total_statutory_burden,
            ip_deduction_share_pct=ip_share_pct,
            variable_bonus_share_pct=bonus_share_pct,
            marginal_pit_rate=marginal_pit,
            effective_pit_rate_pct=effective_pit_pct,
            base_compensation_net=base_net,
            variable_bonus_net=bonus_net,
            cafeteria_benefit_net=cafeteria_net,
            meal_allowance_net=meal_net,
            ppe_capital_net=ppe_net,
            avg_monthly_tco=avg_monthly_tco,
            implied_hourly_cost_adjusted=implied_hourly_adjusted,
            implied_hourly_cost_raw=implied_hourly_raw,
        )

    def print_ledger(self) -> None:
        monthly_cols = [
            "Base", "IP Comp.", "Sick Pay", "Remote", "MedCare",
            "Bonus", "Cafeteria", "PPE", "Taxable", "Net Cash",
        ]
        taxes_cols = ["Social Sec.", "Health Ins.", "PIT"]
        cumulative_cols = ["Taxable", "PPE", "PIT", "Net Cash"]

        top_header = (
                [""]
                + ["Monthly Breakdown"] + [""] * (len(monthly_cols) - 1)
                + ["Statutory Deductions"] + [""] * (len(taxes_cols) - 1)
                + ["Cumulative (YTD)"] + [""] * (len(cumulative_cols) - 1)
        )
        bottom_header = ["Period"] + monthly_cols + taxes_cols + cumulative_cols
        divider = ["-" * len(h) for h in bottom_header]

        rows = [
            [
                r.name,
                r.base_salary, r.honorarium, r.sick_pay, r.remote_work_allowance,
                r.medical_care_cost, r.bonus, r.my_benefit, r.ppe_contribution,
                r.total_monthly_income, r.net_income,
                r.social_security_contribution, r.health_insurance_contribution, r.income_tax,
                r.cumulative_income_from_year_start, r.cumulative_ppe_from_year_start,
                r.cumulative_income_tax_from_year_start, r.cumulative_net_income_from_year_start,
            ]
            for r in self.records
        ]

        print(tabulate([top_header, bottom_header, divider] + rows, floatfmt=".2f", tablefmt="grid"))

    def print_summary(self) -> None:
        s = self.get_summary()
        pit_label = f"{int(s.marginal_pit_rate * 100)}%"

        def share_of_burden(amount: float) -> str:
            pct = (amount / s.total_statutory_burden * 100) if s.total_statutory_burden else 0.0
            return f"{amount:,.2f} PLN ({pct:.1f}%)"

        burden_tco_pct = (
            (s.total_statutory_burden / s.total_employer_tco * 100)
            if s.total_employer_tco
            else 0.0
        )

        summary_rows = [
            ["=== DISBURSEMENT ALLOCATION ===", "", ""],
            ["Net Cash Disbursed (Bank Transfer)", f"{s.total_cash_disbursed:,.2f} PLN", ""],
            ["Cafeteria Benefit Allocation", f"{s.total_cafeteria_benefit:,.2f} PLN", ""],
            ["Meal Allowance Allocation", f"{s.total_meal_allowance:,.2f} PLN", ""],
            ["PPE Pension Capital Contribution", f"{s.total_ppe_capital:,.2f} PLN", ""],
            ["TOTAL NET COMPENSATION PACKAGE", f"{s.total_net_package_with_ppe:,.2f} PLN", ""],
            ["  (Liquid Package, excl. PPE)", f"{s.total_net_liquid_package:,.2f} PLN", ""],
            ["---", "---", "---"],
            [f"=== MARGINAL NET ATTRIBUTION (PIT {pit_label}) ===", "", ""],
            ["Base & IP Compensation (Net)", f"{s.base_compensation_net:,.2f} PLN", ""],
            ["Variable Bonus (Net, post-ZUS/PIT)", f"{s.variable_bonus_net:,.2f} PLN", ""],
            ["Cafeteria Benefit (Net, post-PIT)", f"{s.cafeteria_benefit_net:,.2f} PLN", ""],
            ["Meal Allowance (Net, grossed-up)", f"{s.meal_allowance_net:,.2f} PLN", ""],
            ["PPE Contribution (Net, post-PIT)", f"{s.ppe_capital_net:,.2f} PLN", ""],
            ["TOTAL NET COMPENSATION PACKAGE", f"{s.total_net_package_with_ppe:,.2f} PLN", ""],
            ["---", "---", "---"],
            ["=== ANNUAL TAX & ZUS BURDEN BREAKDOWN ===", "", ""],
            ["Employee Social Security (ZUS)", share_of_burden(s.total_employee_zus), ""],
            ["Health Insurance (NFZ)", share_of_burden(s.total_health_insurance), ""],
            ["Income Tax (PIT)", share_of_burden(float(s.total_pit)), ""],
            ["Employer Social Security (ZUS)", share_of_burden(s.total_employer_zus), ""],
            [
                "TOTAL STATUTORY BURDEN (ZUS + NFZ + PIT)",
                f"{s.total_statutory_burden:,.2f} PLN ({burden_tco_pct:.1f}% of TCO)",
                "",
            ],
            ["---", "---", "---"],
            ["=== FISCAL & STRUCTURAL METRICS ===", "", ""],
            [
                "Effective IP Share (50% KUP)",
                f"{s.ip_deduction_share_pct:.2f}%",
                "Portion of Base+IP eligible for 50% tax-deductible costs",
            ],
            [
                "Variable Bonus Ratio (of Base+IP)",
                f"{s.variable_bonus_share_pct:.2f}% ({s.total_variable_bonus:,.2f} PLN)",
                "",
            ],
            [
                "Effective PIT Rate (Tax / Taxable)",
                f"{s.effective_pit_rate_pct:.2f}%",
                "Actual PIT paid vs. taxable base (after ZUS & KUP)",
            ],
            ["---", "---", "---"],
            ["=== EMPLOYER TCO & UNIT COSTING ===", "", ""],
            ["Annual Employer TCO", f"{s.total_employer_tco:,.2f} PLN", ""],
            ["Average Monthly TCO", f"{s.avg_monthly_tco:,.2f} PLN", ""],
            [
                "Implied Hourly Cost (1792h/yr PTO-adj.)",
                f"{s.implied_hourly_cost_adjusted:,.2f} PLN/h",
                "Cost per actual working hour (250d - 26d PTO)",
            ],
            [
                "Implied Hourly Cost (168h/mo standard)",
                f"{s.implied_hourly_cost_raw:,.2f} PLN/h",
                "Cost per nominal calendar hour (21d * 8h)",
            ],
        ]
        print("\nFiscal Year Compensation & TCO Summary (*benefit taxation included in Net Cash):")
        print(tabulate(summary_rows, tablefmt="simple"))


def print_ip_deduction_sensitivity(
        baseline_configs: list[MonthlyPayrollConfig],
        baseline_aggregator: FiscalYearAggregator,
        levels: Sequence[int] = (0, 50, 55, 60, 65, 70, 75, 80),
) -> None:
    """Runs sensitivity analysis across 50% KUP allocation levels against the configured baseline."""
    actual_cash = sum(r.net_income for r in baseline_aggregator.records)
    actual_liquid = baseline_aggregator.total_net_liquid_package
    actual_total_pool = sum(c.base_salary + c.honorarium for c in baseline_configs)
    actual_pct = (
        sum(c.honorarium for c in baseline_configs) / actual_total_pool * 100
        if actual_total_pool
        else 0.0
    )

    entries: list[tuple[float, str, float, float]] = [
        (actual_pct, f"[BASELINE] {actual_pct:.2f}%", actual_cash, actual_liquid)
    ]

    for pct in levels:
        ratio = pct / 100.0
        sim_configs = [
            cfg.model_copy(
                update={
                    "honorarium": round_to_cents((cfg.base_salary + cfg.honorarium) * ratio),
                    "base_salary": round_to_cents(
                        (cfg.base_salary + cfg.honorarium) * (1.0 - ratio)
                    ),
                }
            )
            for cfg in baseline_configs
        ]
        sim_agg = FiscalYearAggregator([MonthlyPayrollRecord.from_config(c) for c in sim_configs])
        sim_cash = sum(r.net_income for r in sim_agg.records)
        entries.append((float(pct), f"{pct}%", sim_cash, sim_agg.total_net_liquid_package))

    entries.sort(key=lambda x: x[0])

    baseline_0_liquid = next((val for pct, _, _, val in entries if pct == 0.0), 0.0)

    rows = []
    prev_pct: float | None = None
    prev_val: float | None = None

    for pct, label, cash, liquid in entries:
        if prev_pct is not None and prev_val is not None and (pct - prev_pct) >= 0.5:
            per_1pp = (liquid - prev_val) / (pct - prev_pct)
            per_1pp_str = f"{per_1pp:+,.2f} PLN"
        else:
            per_1pp_str = "—"

        rows.append(
            [
                label,
                f"{cash:,.2f} PLN",
                f"{liquid:,.2f} PLN",
                f"{liquid - baseline_0_liquid:+,.2f} PLN",
                f"{liquid - actual_liquid:+,.2f} PLN",
                per_1pp_str,
            ]
        )
        prev_pct = pct
        prev_val = liquid

    headers = [
        "IP Share (50% KUP)",
        "Net Cash (YTD)",
        "Liquid Package (YTD)",
        "Delta vs 0% KUP",
        f"Delta vs Baseline ({actual_pct:.1f}%)",
        "Marginal / +1 pp",
    ]
    print("\n=== IP TAX-DEDUCTIBLE COST (50% KUP) SENSITIVITY ANALYSIS ===")
    print(tabulate(rows, headers=headers, tablefmt="grid"))


def main() -> None:
    if not DEFAULT_CONFIG_PATH.exists():
        answer = input(
            f"Config file not found at '{DEFAULT_CONFIG_PATH}'. "
            "Generate a default 12-month YAML template? [y/n]: "
        ).strip().lower()
        if answer in {"y", "yes"}:
            generate_default_config(DEFAULT_CONFIG_PATH)
            print(
                f"Generated template at '{DEFAULT_CONFIG_PATH}'. "
                "Fill in your payroll values and run the script again."
            )
        else:
            print("Aborted. Provide a valid YAML config file to run the simulation.")
        return

    with DEFAULT_CONFIG_PATH.open("r", encoding="utf-8") as file:
        monthly_data = yaml.safe_load(file) or []

    configs_with_ip = [MonthlyPayrollConfig(**entry) for entry in monthly_data]
    configs_standard = [
        cfg.model_copy(update={"base_salary": cfg.base_salary + cfg.honorarium, "honorarium": 0.0})
        for cfg in configs_with_ip
    ]

    scenarios = {
        "SCENARIO A: IP TAX DEDUCTION (50% KUP)": configs_with_ip,
        "SCENARIO B: STANDARD EMPLOYMENT (0% KUP)": configs_standard,
    }

    results: dict[str, FiscalYearAggregator] = {}
    for title, configs in scenarios.items():
        print(f"\n=== {title} ===")
        aggregator = FiscalYearAggregator([MonthlyPayrollRecord.from_config(cfg) for cfg in configs])
        aggregator.print_ledger()
        aggregator.print_summary()
        results[title] = aggregator

    pkg_with_ip = results["SCENARIO A: IP TAX DEDUCTION (50% KUP)"].get_summary().total_net_package_with_ppe
    pkg_standard = results["SCENARIO B: STANDARD EMPLOYMENT (0% KUP)"].get_summary().total_net_package_with_ppe
    diff = pkg_with_ip - pkg_standard
    diff_pct = (diff / pkg_standard * 100) if pkg_standard else 0.0

    print(f"\n>>> Annual Fiscal Impact of 50% KUP: {diff:+,.2f} PLN ({diff_pct:+.2f}%)")

    print_ip_deduction_sensitivity(
        baseline_configs=configs_with_ip,
        baseline_aggregator=results["SCENARIO A: IP TAX DEDUCTION (50% KUP)"],
    )


if __name__ == "__main__":
    main()
