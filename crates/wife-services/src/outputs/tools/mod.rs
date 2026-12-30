//! Layer 2b (`outputs/tools`): Standalone tool dispatcher and local tool drivers.
//! Strictly Layer 2b: ZERO cross-output imports, ZERO imports of `mind_loop/` or `bootstrap`.

pub mod bilibili;
pub mod browser_common;
pub mod chrome_search;
pub mod her_pc;
pub mod her_sandbox;
pub mod her_sandbox_roguelike;
pub mod her_world;
pub mod lookup;
pub mod registry;
pub mod tool_dispatcher;
