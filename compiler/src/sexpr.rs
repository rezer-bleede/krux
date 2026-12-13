//! Tiny S-expression reader/printer for the krux assembler surface.

#[derive(Clone, Debug, PartialEq)]
pub enum Sexp {
    Atom(String),
    List(Vec<Sexp>),
}

impl Sexp {
    pub fn list(&self) -> Option<&[Sexp]> {
        match self {
            Sexp::List(v) => Some(v),
            _ => None,
        }
    }
    pub fn atom(&self) -> Option<&str> {
        match self {
            Sexp::Atom(s) => Some(s),
            _ => None,
        }
    }
    pub fn head(&self) -> Option<&str> {
        self.list()?.first()?.atom()
    }
}

pub fn parse(src: &str) -> Result<Vec<Sexp>, String> {
    let mut parser = Parser {
        chars: src.chars().peekable(),
        line: 1,
    };
    let mut out = Vec::new();
    loop {
        parser.skip_ws();
        if parser.chars.peek().is_none() {
            return Ok(out);
        }
        out.push(parser.parse_one()?);
    }
}

struct Parser<I: Iterator<Item = char>> {
    chars: std::iter::Peekable<I>,
    line: usize,
}

impl<I: Iterator<Item = char>> Parser<I> {
    fn skip_ws(&mut self) {
        loop {
            match self.chars.peek() {
                Some('\n') => {
                    self.line += 1;
                    self.chars.next();
                }
                Some(c) if c.is_whitespace() => {
                    self.chars.next();
                }
                Some(';') => {
                    while let Some(c) = self.chars.next() {
                        if c == '\n' {
                            self.line += 1;
                            break;
                        }
                    }
                }
                _ => break,
            }
        }
    }

    fn parse_one(&mut self) -> Result<Sexp, String> {
        self.skip_ws();
        match self.chars.next() {
            Some('(') => {
                let mut items = Vec::new();
                loop {
                    self.skip_ws();
                    match self.chars.peek() {
                        Some(')') => {
                            self.chars.next();
                            return Ok(Sexp::List(items));
                        }
                        None => return Err(format!("line {}: unclosed list", self.line)),
                        _ => items.push(self.parse_one()?),
                    }
                }
            }
            Some(')') => Err(format!("line {}: unexpected )", self.line)),
            Some(c) => {
                let mut s = String::new();
                s.push(c);
                while let Some(&next) = self.chars.peek() {
                    if next.is_whitespace() || next == '(' || next == ')' || next == ';' {
                        break;
                    }
                    s.push(next);
                    self.chars.next();
                }
                Ok(Sexp::Atom(s))
            }
            None => Err("unexpected end of input".into()),
        }
    }
}

pub fn print_one(s: &Sexp, out: &mut String) {
    match s {
        Sexp::Atom(a) => out.push_str(a),
        Sexp::List(items) => {
            out.push('(');
            for (i, item) in items.iter().enumerate() {
                if i != 0 {
                    out.push(' ');
                }
                print_one(item, out);
            }
            out.push(')');
        }
    }
}

pub fn print_program(items: &[Sexp]) -> String {
    let mut out = String::new();
    for item in items {
        print_one(item, &mut out);
        out.push('\n');
    }
    out
}
