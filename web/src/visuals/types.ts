import { ComponentType, LazyExoticComponent } from "react";

/** Every visual receives its lesson-file `props` plus the current tour target (or null). */
export type VisualProps = { tourTarget?: string | null } & Record<string, unknown>;

export type VisualEntry = {
  title: string;                       // default title (a lesson can override it)
  source: string;                      // repo path of the component, shown by the "<->" button
  component: LazyExoticComponent<ComponentType<VisualProps>> | ComponentType<VisualProps>;
  wide?: boolean;                      // let the frame break out wider than the text column
};
