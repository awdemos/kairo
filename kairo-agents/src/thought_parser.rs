use std::collections::HashMap;

use kairo_core::KairoError;
use serde_json::Value;

use crate::ToolCall;

#[derive(Debug, Clone, Default, PartialEq)]
pub struct ParsedThought {
    pub thought: String,
    pub action: Option<String>,
    pub observation: Option<String>,
    pub tool_calls: Vec<ToolCall>,
}

#[derive(Debug, Clone, Default)]
pub struct ThoughtParser;

/// Known ReAct field headers. A line is only treated as a field header when it
/// starts with one of these followed by ':' (case-insensitive), so continuation
/// lines containing ':' (e.g. `Note: use http://x`) are kept as text.
const FIELD_HEADERS: [&str; 4] = ["Thought", "Action", "Observation", "Tool"];

impl ThoughtParser {
    pub fn parse(&self, content: &str) -> Result<ParsedThought, KairoError> {
        let mut thought = String::new();
        let mut action: Option<String> = None;
        let mut observation: Option<String> = None;
        let mut tool_calls = Vec::new();

        let mut current_field: Option<&'static str> = None;
        let mut buffer = String::new();

        for line in content.lines() {
            if let Some(field) = Self::field_header(line) {
                if let Some(prev) = current_field {
                    Self::flush(
                        prev,
                        &buffer,
                        &mut thought,
                        &mut action,
                        &mut observation,
                        &mut tool_calls,
                    )?;
                }
                current_field = Some(field);
                buffer = line[field.len()..]
                    .strip_prefix(':')
                    .map(|s| s.trim_start())
                    .unwrap_or_default()
                    .to_string();
                continue;
            }
            // Not a header: keep as continuation text of the current field.
            if current_field.is_some() {
                buffer.push('\n');
                buffer.push_str(line);
            }
        }
        if let Some(field) = current_field {
            Self::flush(
                field,
                &buffer,
                &mut thought,
                &mut action,
                &mut observation,
                &mut tool_calls,
            )?;
        }

        Ok(ParsedThought {
            thought,
            action,
            observation,
            tool_calls,
        })
    }

    /// Returns the canonical field name if `line` starts with a known header
    /// (case-insensitive), otherwise None.
    fn field_header(line: &str) -> Option<&'static str> {
        for &header in &FIELD_HEADERS {
            if line.len() >= header.len() && line[..header.len()].eq_ignore_ascii_case(header) {
                if line[header.len()..].starts_with(':') {
                    return Some(header);
                }
            }
        }
        None
    }

    fn flush(
        field: &str,
        value: &str,
        thought: &mut String,
        action: &mut Option<String>,
        observation: &mut Option<String>,
        tool_calls: &mut Vec<ToolCall>,
    ) -> Result<(), KairoError> {
        match field {
            "Thought" => *thought = value.to_string(),
            "Action" => *action = Some(value.to_string()),
            "Observation" => *observation = Some(value.to_string()),
            "Tool" => {
                let call = Self::parse_tool_call(value)?;
                tool_calls.push(call);
            },
            _ => {},
        }
        Ok(())
    }

    fn parse_tool_call(value: &str) -> Result<ToolCall, KairoError> {
        let (name, rest) = value
            .split_once('(')
            .ok_or_else(|| KairoError::Agent("Invalid tool call format: missing '('".into()))?;

        // Scan for the matching ')' so arguments containing '(' , ')' or ','
        // (e.g. web_search(query="a,b")) are not mis-split.
        let mut depth = 0usize;
        let mut in_quotes = false;
        let mut quote_char = '"';
        let mut args = None;
        for (idx, ch) in rest.char_indices() {
            if in_quotes {
                if ch == quote_char {
                    in_quotes = false;
                }
                continue;
            }
            match ch {
                '"' | '\'' => {
                    in_quotes = true;
                    quote_char = ch;
                },
                '(' => depth += 1,
                ')' => {
                    if depth == 0 {
                        args = Some(&rest[..idx]);
                        break;
                    }
                    depth -= 1;
                },
                _ => {},
            }
        }
        let args = args.ok_or_else(|| {
            KairoError::Agent("Invalid tool call format: missing closing ')'".into())
        })?;

        let mut map = HashMap::new();
        for part in split_top_level(args, ',') {
            let part = part.trim();
            if part.is_empty() {
                continue;
            }
            let (k, v) = part
                .split_once('=')
                .ok_or_else(|| KairoError::Agent(format!("Invalid tool argument: {part}")))?;
            map.insert(k.trim().to_string(), Value::String(unquote(v.trim()).to_string()));
        }

        Ok(ToolCall {
            tool_name: name.trim().to_string(),
            arguments: Value::Object(map.into_iter().collect()),
        })
    }
}

/// Strip a single pair of surrounding quotes (single or double) from `s`.
fn unquote(s: &str) -> &str {
    if s.len() >= 2 {
        let b = s.as_bytes();
        let (first, last) = (b[0], b[s.len() - 1]);
        if (first == b'"' && last == b'"') || (first == b'\'' && last == b'\'') {
            return &s[1..s.len() - 1];
        }
    }
    s
}

/// Split `input` on `sep`, ignoring separators inside quoted strings or
/// nested parentheses.
fn split_top_level(input: &str, sep: char) -> Vec<&str> {
    let mut parts = Vec::new();
    let mut depth = 0usize;
    let mut in_quotes = false;
    let mut quote_char = '"';
    let mut start = 0;
    for (idx, ch) in input.char_indices() {
        if in_quotes {
            if ch == quote_char {
                in_quotes = false;
            }
            continue;
        }
        match ch {
            '"' | '\'' => {
                in_quotes = true;
                quote_char = ch;
            },
            '(' => depth += 1,
            ')' => depth = depth.saturating_sub(1),
            c if c == sep && depth == 0 => {
                parts.push(&input[start..idx]);
                start = idx + 1;
            },
            _ => {},
        }
    }
    parts.push(&input[start..]);
    parts
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_thought_action_tool_and_observation() {
        let text = "Thought: I need to search\nAction: web_search\nTool: web_search(query=rust)\nObservation: results";
        let thought = ThoughtParser.parse(text).unwrap();
        assert_eq!(thought.thought, "I need to search");
        assert_eq!(thought.action, Some("web_search".to_string()));
        assert_eq!(thought.tool_calls.len(), 1);
        assert_eq!(thought.tool_calls[0].tool_name, "web_search");
    }

    #[test]
    fn finish_action_has_no_tools() {
        let text = "Thought: done\nAction: finish";
        let thought = ThoughtParser.parse(text).unwrap();
        assert_eq!(thought.action, Some("finish".to_string()));
        assert!(thought.tool_calls.is_empty());
    }

    #[test]
    fn continuation_lines_with_colons_are_kept() {
        let text = "Thought: plan\nNote: use http://x\nmore text\nAction: go";
        let thought = ThoughtParser.parse(text).unwrap();
        assert_eq!(thought.thought, "plan\nNote: use http://x\nmore text");
        assert_eq!(thought.action, Some("go".to_string()));
    }

    #[test]
    fn headers_are_case_insensitive() {
        let text = "thought: hi\nACTION: finish";
        let thought = ThoughtParser.parse(text).unwrap();
        assert_eq!(thought.thought, "hi");
        assert_eq!(thought.action, Some("finish".to_string()));
    }

    #[test]
    fn unknown_fields_are_not_dropped_silently_when_continuation() {
        // "Notes:" is not a header; it stays part of the Thought text.
        let text = "Thought: a\nNotes: b\nAction: c";
        let thought = ThoughtParser.parse(text).unwrap();
        assert_eq!(thought.thought, "a\nNotes: b");
    }

    #[test]
    fn tool_args_with_commas_and_parens() {
        let text = "Tool: web_search(query=\"a,b\", filter=(x))";
        let thought = ThoughtParser.parse(text).unwrap();
        assert_eq!(thought.tool_calls.len(), 1);
        let call = &thought.tool_calls[0];
        assert_eq!(call.tool_name, "web_search");
        assert_eq!(
            call.arguments.as_object().unwrap()["query"].as_str().unwrap(),
            "a,b"
        );
        assert_eq!(
            call.arguments.as_object().unwrap()["filter"].as_str().unwrap(),
            "(x)"
        );
    }
}