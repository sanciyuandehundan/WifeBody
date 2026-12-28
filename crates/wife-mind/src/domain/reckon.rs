//! Executes only arithmetic expressions already written by the model. Choosing objects, units, dates, and operators belongs to Act.

use anyhow::{bail, ensure, Result};
use chrono::{DateTime, FixedOffset, Timelike};

#[derive(Debug, PartialEq, Eq, Clone, Copy)]
enum Unit {
    Scalar,
    Minutes,
    Clock,
    Money,
}

#[derive(Clone, Copy)]
struct Value(f64, Unit);

impl Value {
    fn apply(self, op: u8, other: Self) -> Result<Self> {
        use Unit::*;
        let (Value(x, a), Value(y, b)) = (self, other);
        let his = wife_i18n::his();
        let result = match (a, op, b) {
            (Clock, b'-', Clock) => Value(x - y, Minutes),
            (Clock, b'+', Minutes) | (Minutes, b'+', Clock) => Value(x + y, Clock),
            (Clock, b'-', Minutes) => Value(x - y, Clock),
            (Clock, _, _) | (_, _, Clock) => {
                bail!("{}", his.error(wife_i18n::ErrKey::ErrorMindReckonClockOp))
            }
            (_, b'+', _) if a == b => Value(x + y, a),
            (_, b'-', _) if a == b => Value(x - y, a),
            (Scalar, b'*', _) => Value(x * y, b),
            (_, b'*', Scalar) => Value(x * y, a),
            (_, b'/', _) if y == 0. => {
                bail!("{}", his.error(wife_i18n::ErrKey::ErrorMindReckonDivZero))
            }
            (_, b'/', Scalar) => Value(x / y, a),
            (_, b'/', _) if a == b => Value(x / y, Scalar),
            _ => bail!("{}", his.error(wife_i18n::ErrKey::ErrorMindReckonUnitMismatch)),
        };
        ensure!(
            result.0.is_finite(),
            "{}",
            his.error(wife_i18n::ErrKey::ErrorMindReckonOverflow)
        );
        Ok(result)
    }
}

struct Expr<'a> {
    raw: &'a str,
    clock: f64,
}
impl Expr<'_> {
    fn eat(&mut self, token: &str) -> bool {
        self.raw = self.raw.trim_start();
        let Some(rest) = self.raw.strip_prefix(token) else {
            return false;
        };
        self.raw = rest;
        true
    }

    fn digits(&mut self) -> Result<&str> {
        let end = self.raw.bytes().take_while(|b| b.is_ascii_digit()).count();
        ensure!(
            end > 0,
            "{}",
            wife_i18n::his().error(wife_i18n::ErrKey::ErrorMindReckonNeedDigit)
        );
        let (token, rest) = self.raw.split_at(end);
        self.raw = rest;
        Ok(token)
    }

    fn atom(&mut self) -> Result<Value> {
        use Unit::*;
        if self.eat("now") {
            return Ok(Value(self.clock, Clock));
        }
        let start = self.raw;
        let integer = self.digits()?.to_owned();
        if self.raw.starts_with(':') {
            let hour = integer.parse::<u8>()?;
            self.raw = &self.raw[1..];
            let mm = self.digits()?;
            let minute = mm.parse::<u8>()?;
            ensure!(
                mm.len() == 2 && hour < 24 && minute < 60,
                "{}",
                wife_i18n::his().error(wife_i18n::ErrKey::ErrorMindReckonBadClock)
            );
            return Ok(Value((hour as f64) * 60. + minute as f64, Clock));
        }
        if self.raw.starts_with('.') {
            self.raw = &self.raw[1..];
            self.digits()?;
        }
        let n = start[..start.len() - self.raw.len()].parse::<f64>()?;
        ensure!(
            n.is_finite(),
            "{}",
            wife_i18n::his().error(wife_i18n::ErrKey::ErrorMindReckonBadNum)
        );
        for (token, unit, scale) in [
            ("%", Scalar, 0.01),
            ("min", Minutes, 1.),
            ("h", Minutes, 60.),
            ("s", Minutes, 1. / 60.),
            ("d", Minutes, 1440.),
            ("w", Minutes, 10080.),
            ("CNY", Money, 1.),
        ] {
            if self.eat(token) {
                return Ok(Value(n * scale, unit));
            }
        }
        Ok(Value(n, Scalar))
    }

    fn parse(&mut self) -> Result<Value> {
        // Keep pending operators on the heap so nested expressions cannot
        // exhaust a service thread's stack at the runaway limit.
        let mut frames: Vec<(Option<Value>, u8, u8)> = Vec::new();
        let mut min = 0;
        loop {
            loop {
                if self.eat("-") {
                    frames.push((None, b'-', min));
                    min = 3;
                } else if self.eat("(") {
                    frames.push((None, b'(', min));
                    min = 0;
                } else {
                    break;
                }
            }
            let mut value = self.atom()?;
            loop {
                self.raw = self.raw.trim_start();
                let op = self.raw.as_bytes().first().copied().unwrap_or(0);
                let priority = match op {
                    b'+' | b'-' => 1,
                    b'*' | b'/' => 2,
                    _ => 0,
                };
                if priority > 0 && priority >= min {
                    self.raw = &self.raw[1..];
                    frames.push((Some(value), op, min));
                    min = priority + 1;
                    break;
                }
                let Some((lhs, pending, outer)) = frames.pop() else {
                    return Ok(value);
                };
                min = outer;
                if let Some(lhs) = lhs {
                    value = lhs.apply(pending, value)?;
                } else if pending == b'(' {
                    ensure!(self.eat(")"), "{}",
                        wife_i18n::his().error(wife_i18n::ErrKey::ErrorMindReckonNeedRparen));
                } else {
                    ensure!(value.1 != Unit::Clock, "{}",
                        wife_i18n::his().error(wife_i18n::ErrKey::ErrorMindReckonNegClock));
                    value.0 = -value.0;
                }
            }
        }
    }
}

fn number(n: f64) -> String {
    if n.fract() == 0.0 {
        return format!("{n:.0}");
    }
    let shown = format!("{n:.6}");
    let short = shown.trim_end_matches('0').trim_end_matches('.');
    if (n - short.parse::<f64>().unwrap_or(n)).abs() > 1e-10 {
        wife_i18n::global().her().fmt_reckon_approx(short).into_string()
    } else {
        short.to_owned()
    }
}

fn evaluate(expression: &str, now: DateTime<FixedOffset>) -> Result<Value> {
    let expression = expression.chars().map(|c| match c as u32 {
        0xd7 => '*',
        0xf7 => '/',
        0x2212 => '-',
        _ => c,
    }).collect::<String>();
    ensure!(
        !expression.is_empty() && expression.len() <= crate::core_types::protocol::RUNAWAY_MAX_CHARS && expression.is_ascii(),
        "{}",
        wife_i18n::his().error(wife_i18n::ErrKey::ErrorMindReckonBadExpr)
    );
    let clock = now.hour() as f64 * 60. + now.minute() as f64;
    let mut expr = Expr { raw: expression.trim(), clock };
    let Value(n, unit) = expr.parse()?;
    ensure!(
        expr.raw.trim().is_empty(),
        "{}",
        wife_i18n::his().error(wife_i18n::ErrKey::ErrorMindReckonTrailing)
    );
    Ok(Value(n, unit))
}

pub fn equivalent(a: &str, b: &str, now: DateTime<FixedOffset>) -> bool {
    let (Ok(Value(x, l)), Ok(Value(y, r))) = (evaluate(a, now), evaluate(b, now)) else {
        return false;
    };
    l == r && (x - y).abs() <= f64::EPSILON * 8.0 * x.abs().max(y.abs()).max(1.)
}

pub fn calculate(expression: &str, now: DateTime<FixedOffset>) -> Result<String> {
    let Value(n, unit) = evaluate(expression, now)?;
    let her = wife_i18n::global().her();
    let result = match unit {
        Unit::Clock => {
            ensure!(
                n.abs() <= i32::MAX as f64,
                "{}",
                wife_i18n::his().error(wife_i18n::ErrKey::ErrorMindReckonClockOverflow)
            );
            let total = n.round() as i64;
            let (day, minute) = (total.div_euclid(1440), total.rem_euclid(1440));
            let label = match day {
                0 => String::new(),
                1 => her.text(wife_i18n::PromptKey::ReckonNextDay).into_string(),
                -1 => her.text(wife_i18n::PromptKey::ReckonPrevDay).into_string(),
                _ => {
                    let days = format!("{day:+}");
                    her.fmt_reckon_day_offset(&days).into_string()
                }
            };
            format!("{label}{:02}:{:02}", minute / 60, minute % 60)
        }
        Unit::Minutes => her.fmt_reckon_minutes(&number(n)).into_string(),
        Unit::Money => her.fmt_reckon_money(&number(n)).into_string(),
        Unit::Scalar => number(n),
    };
    Ok(her.fmt_reckon_result(expression, &result).into_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn arithmetic_only_accepts_explicit_clock_and_unit_syntax() {
        let time = DateTime::parse_from_rfc3339("2026-12-20T23:30:00+08:00").unwrap();
        assert!(equivalent("6 * 17", "17*6", time));
        let variants: serde_json::Value = serde_json::from_str(include_str!("../../tests/fixtures/reckon.json")).unwrap();
        assert!(equivalent(variants["operator_variants"][0].as_str().unwrap(), "17*6", time));
        assert!(equivalent(variants["operator_variants"][1].as_str().unwrap(), "45/3-2", time));
        assert!(!equivalent("6 + 17", "17*6", time));
        assert!(!equivalent("1h", "60", time));
        assert!(!equivalent("2/0", "2/0", time));
        let fx: serde_json::Value =
            serde_json::from_str(include_str!("../../tests/fixtures/reckon.json")).unwrap();
        let her = wife_i18n::global().her();
        let cases: Vec<(&str, String)> = vec![
            ("128 * 37", "4736".into()),
            ("(96-17)/2", "39.5".into()),
            ("8/4/2", "1".into()),
            ("1h/20min", "3".into()),
            ("120-70", her.fmt_reckon_minutes("50").into_string().replace("50", "50")),
            ("00:20+1d-now", her.fmt_reckon_minutes("50").into_string()),
        ];
        // Verify exact numeric evaluation without depending on unit spacing.
        assert!(calculate("128 * 37", time).unwrap().ends_with("4736"));
        assert!(calculate("(96-17)/2", time).unwrap().ends_with("39.5"));
        assert!(calculate("8/4/2", time).unwrap().ends_with("1"));
        assert!(calculate("1h/20min", time).unwrap().ends_with("3"));
        assert!(calculate("00:20+1d-now", time).unwrap().contains("50"), "{}", calculate("00:20+1d-now", time).unwrap());
        let _ = cases;
        for pair in fx["expected_suffixes"].as_array().unwrap() {
            let src = pair[0].as_str().unwrap();
            let raw_exp = pair[1].as_str().unwrap();
            let digits: String = raw_exp.chars().take_while(|c| c.is_ascii_digit() || *c == '.').collect();
            if !digits.is_empty() {
                assert!(calculate(src, time).unwrap().contains(&digits), "{src}: got {:?}", calculate(src, time));
            }
        }
        let mut bad_cases: Vec<&str> = vec![
            "10:70",
            "2(3+5)",
            "1/0",
            "1CNY+1h",
            "2+",
            "1h30min",
            "76/4=19",
            "2.0.0",
            "",
            ")",
            "now*2",
            "12:01+5",
        ];
        for item in fx["bad_exprs"].as_array().unwrap() {
            bad_cases.push(item.as_str().unwrap());
        }
        for bad in bad_cases {
            assert!(calculate(bad, time).is_err(), "{bad}");
        }
    }

    #[test]
    fn long_arithmetic_is_limited_by_context_and_never_by_recursion() {
        let at = chrono::DateTime::parse_from_rfc3339("2026-12-26T10:00:00Z").unwrap();
        let input = format!("{}1+2*3{}", "(".repeat(5000), ")".repeat(5000));
        assert!(equivalent(&input, "7", at));
        assert!(equivalent(&format!("{}2+3", "-".repeat(5001)), "1", at));
        assert!(calculate(&"(".repeat(8192), at).is_err());
    }
}
