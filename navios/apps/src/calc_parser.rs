//! Zero-allocation recursive-descent 32-bit signed integer expression evaluator.
//!
//! Grammar:
//!   expr   := term (('+' | '-') term)*
//!   term   := unary (('*' | '/' | '%') unary)*
//!   unary  := ('+' | '-') unary | primary
//!   primary:= NUMBER | '(' expr ')'

const MAX_DEPTH: usize = 32;

/// Evaluation error returned by [`eval`].
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum CalcError {
    Empty,
    UnexpectedToken,
    UnmatchedParen,
    DivByZero,
    Overflow,
    TooDeep,
}

impl CalcError {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Empty => "empty expression",
            Self::UnexpectedToken => "unexpected token",
            Self::UnmatchedParen => "unmatched parenthesis",
            Self::DivByZero => "division by zero",
            Self::Overflow => "32-bit integer overflow",
            Self::TooDeep => "expression nesting too deep",
        }
    }
}

struct Parser<'a> {
    bytes: &'a [u8],
    pos: usize,
    depth: usize,
}

impl<'a> Parser<'a> {
    fn new(input: &'a str) -> Self {
        Self {
            bytes: input.as_bytes(),
            pos: 0,
            depth: 0,
        }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }

    fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.bytes.get(self.pos).copied()
    }

    fn enter(&mut self) -> Result<(), CalcError> {
        if self.depth >= MAX_DEPTH {
            return Err(CalcError::TooDeep);
        }
        self.depth += 1;
        Ok(())
    }

    fn leave(&mut self) {
        self.depth -= 1;
    }

    fn parse_expr(&mut self) -> Result<i32, CalcError> {
        let mut lhs = self.parse_term()?;
        loop {
            match self.peek() {
                Some(b'+') => {
                    self.pos += 1;
                    let rhs = self.parse_term()?;
                    lhs = lhs.checked_add(rhs).ok_or(CalcError::Overflow)?;
                }
                Some(b'-') => {
                    self.pos += 1;
                    let rhs = self.parse_term()?;
                    lhs = lhs.checked_sub(rhs).ok_or(CalcError::Overflow)?;
                }
                _ => return Ok(lhs),
            }
        }
    }

    fn parse_term(&mut self) -> Result<i32, CalcError> {
        let mut lhs = self.parse_unary()?;
        loop {
            match self.peek() {
                Some(b'*') => {
                    self.pos += 1;
                    let rhs = self.parse_unary()?;
                    lhs = lhs.checked_mul(rhs).ok_or(CalcError::Overflow)?;
                }
                Some(b'/') => {
                    self.pos += 1;
                    let rhs = self.parse_unary()?;
                    if rhs == 0 {
                        return Err(CalcError::DivByZero);
                    }
                    lhs = lhs.checked_div(rhs).ok_or(CalcError::Overflow)?;
                }
                Some(b'%') => {
                    self.pos += 1;
                    let rhs = self.parse_unary()?;
                    if rhs == 0 {
                        return Err(CalcError::DivByZero);
                    }
                    lhs = lhs.checked_rem(rhs).ok_or(CalcError::Overflow)?;
                }
                _ => return Ok(lhs),
            }
        }
    }

    fn parse_unary(&mut self) -> Result<i32, CalcError> {
        match self.peek() {
            Some(b'+') => {
                self.pos += 1;
                self.enter()?;
                let v = self.parse_unary();
                self.leave();
                v
            }
            Some(b'-') => {
                self.pos += 1;
                // Handle `-2147483648` directly without overflowing `i32::MAX`.
                if let Some(b) = self.peek() {
                    if b.is_ascii_digit() {
                        let mag = self.parse_uint()?;
                        const ABS_MIN: u32 = (i32::MAX as u32) + 1;
                        return if mag == ABS_MIN {
                            Ok(i32::MIN)
                        } else if mag <= i32::MAX as u32 {
                            Ok(-(mag as i32))
                        } else {
                            Err(CalcError::Overflow)
                        };
                    }
                }
                self.enter()?;
                let v = self.parse_unary();
                self.leave();
                v?.checked_neg().ok_or(CalcError::Overflow)
            }
            _ => self.parse_primary(),
        }
    }

    fn parse_primary(&mut self) -> Result<i32, CalcError> {
        match self.peek() {
            Some(b'(') => {
                self.pos += 1;
                self.enter()?;
                let v = self.parse_expr();
                self.leave();
                let v = v?;
                match self.peek() {
                    Some(b')') => {
                        self.pos += 1;
                        Ok(v)
                    }
                    _ => Err(CalcError::UnmatchedParen),
                }
            }
            Some(b) if b.is_ascii_digit() => {
                let mag = self.parse_uint()?;
                if mag > i32::MAX as u32 {
                    Err(CalcError::Overflow)
                } else {
                    Ok(mag as i32)
                }
            }
            Some(_) => Err(CalcError::UnexpectedToken),
            None => Err(CalcError::Empty),
        }
    }

    fn parse_uint(&mut self) -> Result<u32, CalcError> {
        let mut acc: u32 = 0;
        let start = self.pos;
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() {
            let d = (self.bytes[self.pos] - b'0') as u32;
            acc = acc
                .checked_mul(10)
                .and_then(|v| v.checked_add(d))
                .ok_or(CalcError::Overflow)?;
            self.pos += 1;
        }
        if self.pos == start {
            return Err(CalcError::UnexpectedToken);
        }
        Ok(acc)
    }
}

/// Evaluate a signed 32-bit integer arithmetic expression.
pub fn eval(input: &str) -> Result<i32, CalcError> {
    let mut parser = Parser::new(input);
    if parser.peek().is_none() {
        return Err(CalcError::Empty);
    }
    let value = parser.parse_expr()?;
    if parser.peek().is_some() {
        return Err(CalcError::UnexpectedToken);
    }
    Ok(value)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn precedence_and_associativity() {
        assert_eq!(eval("1 + 2 * 3"), Ok(7));
        assert_eq!(eval("(1 + 2) * 3"), Ok(9));
        assert_eq!(eval("10 - 3 - 2"), Ok(5));
        assert_eq!(eval("20 / 4 / 2"), Ok(2));
        assert_eq!(eval("17 % 5 + 1"), Ok(3));
        assert_eq!(eval("  (12+8) * (7 - 4) / 5 "), Ok(12));
    }

    #[test]
    fn unary_and_i32_bounds() {
        assert_eq!(eval("-5"), Ok(-5));
        assert_eq!(eval("--5"), Ok(5));
        assert_eq!(eval("+-5"), Ok(-5));
        assert_eq!(eval("2 * -3"), Ok(-6));
        assert_eq!(eval("-(3 + 4)"), Ok(-7));
        assert_eq!(eval("-2147483648"), Ok(i32::MIN));
        assert_eq!(eval("2147483647"), Ok(i32::MAX));
        assert_eq!(eval("2147483648"), Err(CalcError::Overflow));
        assert_eq!(eval("-2147483649"), Err(CalcError::Overflow));
        assert_eq!(eval("2147483647 + 1"), Err(CalcError::Overflow));
        assert_eq!(eval("-(-2147483648)"), Err(CalcError::Overflow));
        assert_eq!(eval("-2147483648 / -1"), Err(CalcError::Overflow));
        assert_eq!(eval("-2147483648 % -1"), Err(CalcError::Overflow));
    }

    #[test]
    fn error_cases() {
        assert_eq!(eval(""), Err(CalcError::Empty));
        assert_eq!(eval("   "), Err(CalcError::Empty));
        assert_eq!(eval("1 / 0"), Err(CalcError::DivByZero));
        assert_eq!(eval("1 % (2 - 2)"), Err(CalcError::DivByZero));
        assert_eq!(eval("(1 + 2"), Err(CalcError::UnmatchedParen));
        assert_eq!(eval("1 + 2)"), Err(CalcError::UnexpectedToken));
        assert_eq!(eval("1 +"), Err(CalcError::Empty));
        assert_eq!(eval("1 2"), Err(CalcError::UnexpectedToken));
        assert_eq!(eval("abc"), Err(CalcError::UnexpectedToken));
        assert_eq!(
            eval("((((((((((((((((((((((((((((((((((1))))))))))))))))))))))))))))))))))"),
            Err(CalcError::TooDeep)
        );
    }
}
