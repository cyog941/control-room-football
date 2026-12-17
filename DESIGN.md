---
name: Control Room
description: Calm, decisive football intelligence for elite matchday decisions.
colors:
  technical-ink: "#0B0D0C"
  tactical-surface: "#121513"
  raised-surface: "#181C19"
  structural-line: "#303631"
  floodlight-text: "#F3F5F3"
  touchline-muted: "#ADB5AF"
  pitch-green: "#173B24"
  evidence-blue: "#42A5FF"
  decision-red: "#FF5C58"
  review-amber: "#FFC857"
typography:
  display:
    fontFamily: "-apple-system, BlinkMacSystemFont, Segoe UI, system-ui, sans-serif"
    fontSize: "2.5rem"
    fontWeight: 650
    lineHeight: 1.05
    letterSpacing: "-0.035em"
  headline:
    fontFamily: "-apple-system, BlinkMacSystemFont, Segoe UI, system-ui, sans-serif"
    fontSize: "1.5rem"
    fontWeight: 650
    lineHeight: 1.2
    letterSpacing: "-0.02em"
  body:
    fontFamily: "-apple-system, BlinkMacSystemFont, Segoe UI, system-ui, sans-serif"
    fontSize: "1rem"
    fontWeight: 450
    lineHeight: 1.6
    letterSpacing: "0.01em"
  label:
    fontFamily: "-apple-system, BlinkMacSystemFont, Segoe UI, system-ui, sans-serif"
    fontSize: "0.75rem"
    fontWeight: 700
    lineHeight: 1.25
    letterSpacing: "0.1em"
rounded:
  square: "0px"
  control: "4px"
  surface: "8px"
spacing:
  xs: "4px"
  sm: "8px"
  md: "12px"
  lg: "24px"
  xl: "48px"
  section: "64px"
components:
  replay-select:
    backgroundColor: "{colors.raised-surface}"
    textColor: "{colors.floodlight-text}"
    rounded: "{rounded.control}"
    padding: "10px 36px 10px 12px"
    height: "44px"
  status-badge:
    backgroundColor: "{colors.technical-ink}"
    textColor: "{colors.touchline-muted}"
    rounded: "{rounded.square}"
    padding: "7px 9px"
  evidence-surface:
    backgroundColor: "{colors.tactical-surface}"
    textColor: "{colors.floodlight-text}"
    rounded: "{rounded.square}"
    padding: "24px"
---

# Design System: Control Room

## Overview

**Creative North Star: "The Technical Area"**

Control Room should feel like a trusted decision surface beside an elite football technical area: composed under pressure, easy to scan, and visibly grounded in evidence. The atmosphere is dark because a coach or analyst may use it on a large monitor in a dim match-analysis room while making time-sensitive decisions. The interface remains quiet so video, the current decision, and its trade-off command attention.

Premier League seriousness appears through density, precision, football language, and disciplined state colour. Arsenal's control-oriented identity is reflected in the product's balance of attacking threat and defensive stability, never through copied club marks or graphic treatment.

The system rejects generic SaaS card grids, video-game HUDs, futuristic AI decoration, academic notebook density, broadcast spectacle, imitation Arsenal branding, and any styling that disguises incomplete evidence.

**Key Characteristics:**

- One obvious decision on every screen.
- Source footage and pitch evidence carry the visual weight.
- Flat structural layers with exact alignment.
- Restrained colour used only for team identity, evidence, and state.
- Familiar controls that disappear into the coaching task.

## Colors

The palette combines ink-dark working surfaces, floodlight neutrals, pitch green, and three disciplined semantic signals.

### Primary

- **Decision Red:** Reserved for a confirmed threat or destructive action. It never decorates inactive UI.

### Secondary

- **Evidence Blue:** Identifies one detected team and trusted informational focus.
- **Pitch Green:** Used only for the tactical playing surface and football-space context.

### Tertiary

- **Review Amber:** Signals limited evidence or a moment requiring staff review.

### Neutral

- **Technical Ink:** The full-page working environment.
- **Tactical Surface:** The first structural layer for grouped evidence.
- **Raised Surface:** Interactive controls and intentionally elevated regions.
- **Structural Line:** Quiet boundaries and dividers.
- **Floodlight Text:** Primary copy and current decisions.
- **Touchline Muted:** Secondary labels, provenance, and limitations.

**The State Has a Job Rule.** Saturated colour is forbidden unless it communicates team identity, evidence status, or tactical state.

**The Club Restraint Rule.** Red may evoke elite North London matchday intensity, but no screen may resemble copied Arsenal branding.

## Typography

**Display Font:** Native system sans with platform fallbacks

**Body Font:** Native system sans with platform fallbacks

**Character:** One precise sans-serif family creates immediate familiarity and zero font-loading delay. Hierarchy comes from meaningful differences in scale, weight, colour, and space.

### Hierarchy

- **Display:** Used only for the current coaching decision and never for navigation.
- **Headline:** Used for major evidence regions and the suggested review.
- **Body:** Used for explanations and trade-offs, with a maximum measure of 70 characters.
- **Label:** Used for short uppercase state and metadata labels.

**The Five-Second Rule.** The decision headline must remain readable before any supporting measurement is inspected.

**The Native Confidence Rule.** Decorative display fonts are forbidden. The product should feel installed, immediate, and trustworthy.

## Elevation

Control Room is flat by default. Depth comes from tonal separation, borders, and space rather than visible shadows. A control may lighten by one surface step on hover or focus, but it never floats theatrically above the match.

**The Technical Surface Rule.** If a shadow is clearly visible, remove it. Matchday software should feel fixed in place.

## Components

### Buttons

- **Shape:** Compact, gently squared controls using the control radius.
- **Primary:** Floodlight text on a raised neutral surface with a complete border.
- **Hover / Focus:** One tonal step brighter on hover and a high-contrast evidence-blue focus outline.
- **Secondary:** Transparent until interaction, with no coloured fill at rest.

### Chips

- **Style:** Square status labels with a full one-pixel border and uppercase label typography.
- **State:** Text always names the state. Colour never communicates state alone.

### Cards / Containers

- **Corner Style:** Square for evidence media; gently squared only for independent decision surfaces.
- **Background:** Technical Ink, Tactical Surface, or Raised Surface.
- **Shadow Strategy:** None at rest.
- **Border:** One-pixel Structural Line when a true boundary is needed.
- **Internal Padding:** Twenty-four pixels for evidence; forty-eight pixels around the dominant decision when space permits.

### Inputs / Fields

- **Style:** Raised Surface, complete border, control radius, and a minimum 44-pixel touch target.
- **Focus:** Evidence-blue outline outside the control.
- **Error / Disabled:** Plain-language state with readable muted text. Opacity alone is forbidden.

### Navigation

The top bar is compact, stable, and left aligned. Product identity is subordinate to the coaching task. Replay and team selectors retain familiar native behaviour on desktop and touch devices.

### Decision Story

The signature component presents one state, one headline, one explanation, one suggested review, one trade-off, and one evidence-strength label. These are one narrative, never an equal card grid.

### Video Evidence Modes

The source camera has one compact, three-option control: Clean, Tracking, and
Tactical. Clean preserves untouched footage. Tracking shows measured detector
boxes, classes, track IDs, and confidence without naming players. Tactical uses
team colour and only publishes objects with authoritative pitch coordinates.

Overlay strokes are two to three pixels at display scale. Labels use Matchday
Label typography on Technical Ink with a complete one-pixel border in the
object's evidence colour. The canvas never receives pointer input, never
obscures native video controls intentionally, and clears outside the measured
time window.

**The Two Evidence Levels Rule.** Tracking may expose raw measured detections
for inspection. Tactical overlays require reliable pitch alignment and withhold
unmapped objects.

## Do's and Don'ts

### Do:

- **Do** make the current decision the strongest element in size, weight, contrast, position, and surrounding space.
- **Do** keep source video larger than derived tactical imagery.
- **Do** state Threat, Opportunity, Balanced, or No reliable view in text.
- **Do** pair every attacking opportunity with its defensive trade-off.
- **Do** use a 4-point spacing system and minimum 44-pixel interactive targets.
- **Do** preserve keyboard focus, reduced-motion support, colour-blind-safe state labels, and WCAG 2.1 AA contrast.

### Don't:

- **Don't** build a generic SaaS dashboard assembled from interchangeable metric cards.
- **Don't** create a video-game or betting HUD filled with competing overlays.
- **Don't** use neon glows, decorative gradients, glass panels, or theatrical AI animation.
- **Don't** turn the interface into an academic notebook that requires statistical fluency.
- **Don't** imitate a broadcast package that values spectacle over interaction.
- **Don't** copy Arsenal crests, kit graphics, proprietary-looking terminology, or brand treatment.
- **Don't** use confidence styling to disguise incomplete evidence.
- **Don't** use coloured side-stripe borders, gradient text, nested cards, or modal dialogs as a first solution.
