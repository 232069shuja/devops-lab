import { Routes } from '@angular/router';

export const routes: Routes = [
  { path: '', pathMatch: 'full', redirectTo: 'read' },
  { path: 'read', title: 'Read · Margin Notes', loadComponent: () => import('./pages/read').then((m) => m.ReadPage) },
  { path: 'probe', title: 'Probe · Margin Notes', loadComponent: () => import('./pages/probe').then((m) => m.ProbePage) },
  { path: 'saved', title: 'Saved · Margin Notes', loadComponent: () => import('./pages/saved').then((m) => m.SavedPage) },
  { path: 'findings', title: 'Findings · Margin Notes', loadComponent: () => import('./pages/findings').then((m) => m.FindingsPage) },
  { path: '**', redirectTo: 'read' },
];
